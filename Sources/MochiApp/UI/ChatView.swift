import MochiCore
import PhotosUI
import SwiftUI
import UIKit

public struct ChatView: View {
    @ObservedObject var state: AppState
    @ObservedObject private var voice: VoiceController

    @State private var inputText = ""
    @State private var showSetup = false
    @State private var showThreads = false
    @State private var showWorkspace = false
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var isNearBottom = true
    @FocusState private var isComposerFocused: Bool

    public init(state: AppState) {
        self.state = state
        _voice = ObservedObject(wrappedValue: state.voice)
    }

    public var body: some View {
        NavigationStack {
            ZStack(alignment: .bottom) {
                MochiTheme.canvas.ignoresSafeArea()

                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 18) {
                            if state.isModelLoading {
                                statusBanner(text: "Waking up Mochi...", isWarning: false)
                            } else if state.modelStatus?.isReady == false {
                                Button {
                                    showSetup = true
                                } label: {
                                    statusBanner(text: "Brain not installed yet. Open Settings", isWarning: true)
                                }
                                .buttonStyle(.plain)
                            }

                            let messages = state.activeConversation.messages
                            if messages.isEmpty && !showStreamingHere {
                                emptyWelcomeState
                            } else {
                                ForEach(messages) { msg in
                                    MessageRow(
                                        message: msg,
                                        onDelete: {
                                            state.deleteMessage(id: msg.id)
                                        }
                                    )
                                }
                                if showStreamingHere {
                                    streamingAssistantRow
                                        .id("streaming_anchor")
                                }
                            }

                            Color.clear
                                .frame(height: 1)
                                .id("bottom_anchor")
                                .onAppear { isNearBottom = true }
                                .onDisappear { isNearBottom = false }
                        }
                        .padding(.horizontal, 16)
                        .padding(.top, 12)
                        .padding(.bottom, 16)
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .contentShape(Rectangle())
                    .onTapGesture {
                        isComposerFocused = false
                    }
                    .onChange(of: state.streamingReply) { _, _ in
                        guard isNearBottom, showStreamingHere else { return }
                        proxy.scrollTo("bottom_anchor", anchor: .bottom)
                    }
                    .onChange(of: state.streamingThought) { _, _ in
                        guard isNearBottom, showStreamingHere else { return }
                        proxy.scrollTo("bottom_anchor", anchor: .bottom)
                    }
                    .onChange(of: state.activeConversation.messages.count) { _, _ in
                        if isNearBottom {
                            withAnimation(.easeOut(duration: 0.18)) {
                                proxy.scrollTo("bottom_anchor", anchor: .bottom)
                            }
                        }
                    }
                    .onChange(of: state.activeConvID) { _, _ in
                        isNearBottom = true
                        proxy.scrollTo("bottom_anchor", anchor: .bottom)
                    }
                    .overlay(alignment: .bottomTrailing) {
                        if !isNearBottom && !state.activeConversation.messages.isEmpty {
                            Button {
                                isNearBottom = true
                                withAnimation(.easeOut(duration: 0.2)) {
                                    proxy.scrollTo("bottom_anchor", anchor: .bottom)
                                }
                            } label: {
                                Image(systemName: "arrow.down")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(MochiTheme.inkPrimary)
                                    .frame(width: 34, height: 34)
                                    .background(MochiTheme.surfaceElevated)
                                    .clipShape(Circle())
                                    .overlay(Circle().stroke(MochiTheme.hairline, lineWidth: 0.5))
                            }
                            .padding(.trailing, 16)
                            .padding(.bottom, 10)
                        }
                    }
                }
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                composerBar
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        isComposerFocused = false
                        showThreads = true
                    } label: {
                        Image(systemName: "line.3.horizontal")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }
                }

                ToolbarItem(placement: .principal) {
                    Text(state.activeConversation.title == "New Chat" ? "Mochi" : state.activeConversation.title)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(MochiTheme.inkPrimary)
                        .lineLimit(1)
                }

                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button {
                        isComposerFocused = false
                        showWorkspace = true
                    } label: {
                        Image(systemName: "folder")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }

                    Button {
                        isComposerFocused = false
                        state.createNewConversation()
                    } label: {
                        Image(systemName: "square.and.pencil")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }

                    Button {
                        isComposerFocused = false
                        showSetup = true
                    } label: {
                        Image(systemName: "slider.horizontal.3")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }
                }

                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button {
                        isComposerFocused = false
                    } label: {
                        Image(systemName: "keyboard.chevron.compact.down")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }
                }
            }
            .sheet(isPresented: $showSetup) {
                SetupSheet(state: state)
                    .tint(MochiTheme.inkPrimary)
            }
            .sheet(isPresented: $showWorkspace) {
                WorkspaceSheet(state: state)
                    .tint(MochiTheme.inkPrimary)
            }
            .sheet(isPresented: $showThreads) {
                ThreadsDrawer(state: state)
                    .tint(MochiTheme.inkPrimary)
            }
            .onChange(of: selectedPhotoItem) { _, item in
                guard let item else { return }
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self) {
                        await state.attachPhotoData(data)
                    }
                    selectedPhotoItem = nil
                }
            }
            .task {
                if state.modelStatus?.isReady == true && !state.isModelLoaded {
                    await state.loadModelIfReady()
                }
            }
        }
    }

    private var showStreamingHere: Bool {
        state.isGenerating && state.generatingConvID == state.activeConversation.id
    }

    private var emptyWelcomeState: some View {
        VStack(spacing: 12) {
            Spacer(minLength: 90)
            Image("MochiAvatar")
                .resizable()
                .scaledToFill()
                .frame(width: 68, height: 68)
                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .stroke(MochiTheme.hairline, lineWidth: 0.5)
                )

            Text("Mochi")
                .font(.title3.weight(.semibold))
                .foregroundStyle(MochiTheme.inkPrimary)

            Text(state.webSearchEnabled ? "Runs locally on your iPhone." : "All offline on your iPhone.")
                .font(.subheadline)
                .foregroundStyle(MochiTheme.inkSecondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 36)
    }

    private func statusBanner(text: String, isWarning: Bool) -> some View {
        HStack(spacing: 8) {
            if state.isModelLoading {
                ProgressView()
                    .controlSize(.small)
                    .tint(MochiTheme.inkSecondary)
            } else {
                Circle()
                    .fill(isWarning ? MochiTheme.warn : MochiTheme.inkSecondary)
                    .frame(width: 7, height: 7)
            }
            Text(text)
                .font(.caption)
                .foregroundStyle(isWarning ? MochiTheme.warn : MochiTheme.inkSecondary)
            Spacer()
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(MochiTheme.surface)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(MochiTheme.hairline, lineWidth: 0.5)
        )
    }

    private var streamingAssistantRow: some View {
        VStack(alignment: .leading, spacing: 10) {
            AssistantAuthorHeader(timestamp: "now")

            if !state.streamingThought.isEmpty {
                DisclosureGroup("Thinking...") {
                    Text(state.streamingThought)
                        .font(.caption)
                        .foregroundStyle(MochiTheme.inkSecondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.top, 4)
                }
                .font(.caption.weight(.medium))
                .foregroundStyle(MochiTheme.inkSecondary)
                .tint(MochiTheme.inkSecondary)
            }

            if !state.activeWorkSteps.isEmpty {
                ForEach(state.activeWorkSteps) { step in
                    Label(step.label, systemImage: step.kind == "vision" ? "eye" : "magnifyingglass")
                        .font(.caption2)
                        .foregroundStyle(MochiTheme.inkSecondary)
                }
            }

            if state.streamingReply.isEmpty {
                HStack(spacing: 6) {
                    ProgressView()
                        .controlSize(.small)
                        .tint(MochiTheme.inkSecondary)
                    Text(state.isIdleGenerating ? "Idle check-in..." : (state.streamingThought.isEmpty ? "Reading..." : "Thinking..."))
                        .font(.subheadline)
                        .foregroundStyle(MochiTheme.inkSecondary)
                }
            } else {
                RichMessageView(text: state.streamingReply, fallbackMotionHTML: nil, isStreaming: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var composerBar: some View {
        VStack(spacing: 0) {
            if let err = state.modelError ?? voice.voiceError {
                HStack(spacing: 8) {
                    Circle()
                        .fill(MochiTheme.warn)
                        .frame(width: 7, height: 7)
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(MochiTheme.warn)
                        .lineLimit(3)
                    Spacer()
                    Button {
                        state.modelError = nil
                        voice.voiceError = nil
                    } label: {
                        Image(systemName: "xmark")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(MochiTheme.inkSecondary)
                            .padding(4)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(MochiTheme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(MochiTheme.hairline, lineWidth: 0.5)
                )
                .padding(.horizontal, 12)
                .padding(.top, 6)
            }

            VStack(alignment: .leading, spacing: 8) {
                if let photoData = state.pendingPhotoPreviewData {
                    HStack(spacing: 10) {
                        if let uiImg = UIImage(data: photoData) {
                            Image(uiImage: uiImg)
                                .resizable()
                                .scaledToFill()
                                .frame(width: 44, height: 44)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            Text(state.isAnalyzingPhoto ? "Scanning photo..." : "Photo attached")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(MochiTheme.inkPrimary)
                            if let ctx = state.pendingPhotoContext, !ctx.isEmpty {
                                Text(ctx.replacingOccurrences(of: "\n", with: " "))
                                    .font(.caption2)
                                    .foregroundStyle(MochiTheme.inkSecondary)
                                    .lineLimit(1)
                            }
                        }
                        Spacer()
                        Button {
                            state.clearPendingPhoto()
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(MochiTheme.inkSecondary)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 12)
                    .padding(.top, 10)
                }

                if voice.isListening {
                    HStack(spacing: 8) {
                        Circle()
                            .fill(MochiTheme.destructive)
                            .frame(width: 8, height: 8)
                        Text(voice.liveTranscript.isEmpty ? "Listening..." : voice.liveTranscript)
                            .font(.subheadline)
                            .foregroundStyle(MochiTheme.inkPrimary)
                            .lineLimit(2)
                        Spacer()
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 10)
                }

                TextField("Message Mochi", text: $inputText, axis: .vertical)
                    .focused($isComposerFocused)
                    .lineLimit(1...6)
                    .font(.body)
                    .foregroundStyle(MochiTheme.inkPrimary)
                    .padding(.horizontal, 14)
                    .padding(.top, (state.pendingPhotoPreviewData == nil && !voice.isListening) ? 12 : 2)

                HStack(spacing: 8) {
                    PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                        Image(systemName: "photo")
                            .font(.system(size: 16, weight: .medium))
                            .foregroundStyle(MochiTheme.inkSecondary)
                            .frame(width: 34, height: 34)
                    }
                    .buttonStyle(.plain)

                    Button {
                        state.voiceReplyEnabled.toggle()
                        if !state.voiceReplyEnabled {
                            voice.stopSpeaking()
                        }
                    } label: {
                        Image(systemName: state.voiceReplyEnabled ? "speaker.wave.2.fill" : "speaker.slash")
                            .font(.system(size: 15, weight: .medium))
                            .foregroundStyle(state.voiceReplyEnabled ? MochiTheme.inkPrimary : MochiTheme.inkSecondary)
                            .frame(width: 34, height: 34)
                    }
                    .buttonStyle(.plain)

                    Spacer()

                    Button {
                        if voice.isListening {
                            voice.stopListening()
                        } else {
                            isComposerFocused = false
                            Task {
                                await voice.startListening { finalText in
                                    if inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                        inputText = finalText
                                    } else {
                                        inputText += " " + finalText
                                    }
                                    isComposerFocused = true
                                }
                            }
                        }
                    } label: {
                        Image(systemName: voice.isListening ? "mic.fill" : "mic")
                            .font(.system(size: 16, weight: .medium))
                            .foregroundStyle(voice.isListening ? MochiTheme.destructive : MochiTheme.inkSecondary)
                            .frame(width: 34, height: 34)
                    }
                    .buttonStyle(.plain)

                    if state.isGenerating {
                        Button {
                            state.cancelGeneration()
                        } label: {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundStyle(.white)
                                .frame(width: 32, height: 32)
                                .background(MochiTheme.destructive)
                                .clipShape(Circle())
                        }
                        .buttonStyle(.plain)
                    } else {
                        let canSend = !inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !state.isAnalyzingPhoto && !state.isModelLoading
                        Button {
                            let txt = inputText
                            inputText = ""
                            isComposerFocused = false
                            guard state.isModelLoaded else {
                                Task {
                                    await state.loadModelIfReady()
                                    if state.isModelLoaded {
                                        await state.sendUserMessage(txt)
                                    } else if inputText.isEmpty {
                                        inputText = txt
                                    }
                                }
                                return
                            }
                            Task { await state.sendUserMessage(txt) }
                        } label: {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 15, weight: .bold))
                                .foregroundStyle(canSend ? MochiTheme.actionInk : MochiTheme.inkTertiary)
                                .frame(width: 32, height: 32)
                                .background(canSend ? MochiTheme.actionFill : MochiTheme.surfaceElevated)
                                .clipShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .disabled(!canSend)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.bottom, 8)
            }
            .background(MochiTheme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .stroke(MochiTheme.hairline, lineWidth: 0.5)
            )
            .padding(.horizontal, 12)
            .padding(.top, 6)
            .padding(.bottom, 8)
        }
        .background(MochiTheme.canvas)
    }
}

private struct AssistantAuthorHeader: View {
    let timestamp: String

    var body: some View {
        HStack(spacing: 8) {
            Image("MochiAvatar")
                .resizable()
                .scaledToFill()
                .frame(width: 20, height: 20)
                .clipShape(Circle())

            Text("Mochi")
                .font(.caption.weight(.semibold))
                .foregroundStyle(MochiTheme.inkPrimary)

            if !timestamp.isEmpty {
                Text(timestamp)
                    .font(.caption2)
                    .foregroundStyle(MochiTheme.inkTertiary)
            }
        }
    }
}

private struct MessageRow: View {
    let message: ChatMessage
    let onDelete: () -> Void

    @State private var showThinking = false
    @State private var showTools = false
    @State private var copied = false

    private var isUser: Bool { message.role == "user" }

    var body: some View {
        if isUser {
            VStack(alignment: .trailing, spacing: 4) {
                if !message.workSteps.isEmpty {
                    Text("Photo attached")
                        .font(.caption2)
                        .foregroundStyle(MochiTheme.inkSecondary)
                }
                Text(message.text)
                    .font(.body)
                    .foregroundStyle(MochiTheme.inkPrimary)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(MochiTheme.userBubble)
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            }
            .padding(.leading, 48)
            .frame(maxWidth: .infinity, alignment: .trailing)
            .contextMenu {
                Button {
                    UIPasteboard.general.string = message.text
                } label: {
                    Label("Copy", systemImage: "doc.on.doc")
                }
                Button(role: .destructive, action: onDelete) {
                    Label("Delete", systemImage: "trash")
                }
            }
        } else {
            VStack(alignment: .leading, spacing: 8) {
                AssistantAuthorHeader(timestamp: message.timestamp)

                if !message.thought.isEmpty {
                    DisclosureGroup("Thought process", isExpanded: $showThinking) {
                        Text(message.thought)
                            .font(.caption)
                            .foregroundStyle(MochiTheme.inkSecondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.top, 4)
                    }
                    .font(.caption.weight(.medium))
                    .foregroundStyle(MochiTheme.inkSecondary)
                    .tint(MochiTheme.inkSecondary)
                }

                if !message.workSteps.isEmpty {
                    let count = message.workSteps.count
                    let title = count == 1 ? "1 check" : "\(count) checks"
                    DisclosureGroup(title, isExpanded: $showTools) {
                        VStack(alignment: .leading, spacing: 6) {
                            ForEach(message.workSteps) { step in
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(step.label)
                                        .font(.caption.weight(.medium))
                                        .foregroundStyle(MochiTheme.inkPrimary)
                                    if !step.detail.isEmpty {
                                        Text(step.detail)
                                            .font(.caption2)
                                            .foregroundStyle(MochiTheme.inkSecondary)
                                    }
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.top, 4)
                    }
                    .font(.caption.weight(.medium))
                    .foregroundStyle(MochiTheme.inkSecondary)
                    .tint(MochiTheme.inkSecondary)
                }

                RichMessageView(
                    text: message.text,
                    fallbackMotionHTML: message.motionHTML,
                    isStreaming: false
                )

                HStack(spacing: 14) {
                    Button {
                        UIPasteboard.general.string = message.text
                        copied = true
                        Task {
                            try? await Task.sleep(for: .seconds(1.5))
                            copied = false
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: copied ? "checkmark" : "doc.on.doc")
                            Text(copied ? "Copied" : "Copy")
                        }
                        .font(.caption2)
                        .foregroundStyle(MochiTheme.inkTertiary)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.top, 2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contextMenu {
                Button {
                    UIPasteboard.general.string = message.text
                } label: {
                    Label("Copy", systemImage: "doc.on.doc")
                }
                Button(role: .destructive, action: onDelete) {
                    Label("Delete", systemImage: "trash")
                }
            }
        }
    }
}

private struct ThreadsDrawer: View {
    @ObservedObject var state: AppState
    @Environment(\.dismiss) private var dismiss
    @State private var searchQuery = ""

    private var filtered: [ConversationThread] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return state.conversations }
        return state.conversations.filter {
            $0.title.lowercased().contains(q)
                || ($0.messages.last?.text.lowercased().contains(q) ?? false)
        }
    }

    var body: some View {
        NavigationStack {
            List {
                ForEach(filtered) { conv in
                    let isActive = conv.id == state.activeConvID
                    Button {
                        state.selectConversation(conv.id)
                        dismiss()
                    } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(conv.title)
                                    .font(.subheadline.weight(isActive ? .semibold : .regular))
                                    .foregroundStyle(MochiTheme.inkPrimary)
                                    .lineLimit(1)
                                Spacer()
                                Text("\(conv.messages.count)")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(MochiTheme.inkTertiary)
                            }
                            if let last = conv.messages.last, !last.text.isEmpty {
                                Text(last.text.replacingOccurrences(of: "\n", with: " "))
                                    .font(.caption)
                                    .foregroundStyle(MochiTheme.inkSecondary)
                                    .lineLimit(1)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                    .listRowBackground(isActive ? MochiTheme.surfaceElevated : MochiTheme.surface)
                    .swipeActions {
                        Button(role: .destructive) {
                            state.deleteConversation(conv.id)
                        } label: {
                            Label("Delete", systemImage: "trash")
                        }
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .background(MochiTheme.drawer)
            .searchable(text: $searchQuery, prompt: "Search chats")
            .navigationTitle("Chats")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        state.createNewConversation()
                        dismiss()
                    } label: {
                        Label("New Chat", systemImage: "square.and.pencil")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .foregroundStyle(MochiTheme.inkPrimary)
                }
            }
            .safeAreaInset(edge: .bottom) {
                Button {
                    dismiss()
                    state.lockVault()
                } label: {
                    Label("Lock Vault", systemImage: "lock.fill")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(MochiTheme.inkSecondary)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(MochiTheme.surface)
                        .overlay(alignment: .top) { Rectangle().fill(MochiTheme.hairline).frame(height: 0.5) }
                }
                .buttonStyle(.plain)
            }
        }
    }
}
