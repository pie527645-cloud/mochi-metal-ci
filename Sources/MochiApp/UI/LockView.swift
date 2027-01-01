import SwiftUI
import UniformTypeIdentifiers

public struct LockView: View {
    @ObservedObject var state: AppState
    @State private var passphrase = ""
    @State private var showingImporter = false
    @FocusState private var isFieldFocused: Bool

    public var body: some View {
        ZStack {
            MochiTheme.canvas
                .ignoresSafeArea()
                .onTapGesture {
                    isFieldFocused = false
                }

            VStack(spacing: 24) {
                Spacer()

                VStack(spacing: 12) {
                    Image("MochiAvatar")
                        .resizable()
                        .scaledToFill()
                        .frame(width: 84, height: 84)
                        .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 20, style: .continuous)
                                .stroke(MochiTheme.hairline, lineWidth: 0.5)
                        )

                    Text("Mochi")
                        .font(.title.bold())
                        .foregroundStyle(MochiTheme.inkPrimary)

                    Text(state.hasExistingVault
                         ? "Enter your passphrase to unlock."
                         : "Create a passphrase, or import your vault from Files.")
                        .font(.subheadline)
                        .foregroundStyle(MochiTheme.inkSecondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 28)
                }

                VStack(spacing: 12) {
                    SecureField("Passphrase (min 6 characters)", text: $passphrase)
                        .focused($isFieldFocused)
                        .textContentType(.password)
                        .submitLabel(.go)
                        .padding(14)
                        .background(MochiTheme.surface)
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .stroke(MochiTheme.hairline, lineWidth: 0.5)
                        )
                        .foregroundStyle(MochiTheme.inkPrimary)
                        .onSubmit { submitUnlock() }

                    if let err = state.lockError {
                        Text(err)
                            .font(.footnote)
                            .foregroundStyle(MochiTheme.warn)
                            .multilineTextAlignment(.center)
                    }

                    let canUnlock = passphrase.count >= 6 && !state.isUnlocking
                    Button(action: submitUnlock) {
                        HStack(spacing: 8) {
                            if state.isUnlocking {
                                ProgressView()
                                    .controlSize(.small)
                                    .tint(MochiTheme.actionInk)
                            }
                            Text(state.isUnlocking
                                 ? "Unlocking..."
                                 : (state.hasExistingVault ? "Unlock" : "Create Vault"))
                                .font(.headline)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(canUnlock ? MochiTheme.actionFill : MochiTheme.surfaceElevated)
                        .foregroundStyle(canUnlock ? MochiTheme.actionInk : MochiTheme.inkTertiary)
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }
                    .disabled(!canUnlock)

                    if state.canBiometricUnlock {
                        Button {
                            isFieldFocused = false
                            Task { await state.unlockWithBiometrics() }
                        } label: {
                            Label("Unlock with Face ID", systemImage: "faceid")
                                .font(.subheadline.weight(.medium))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 13)
                                .background(MochiTheme.surface)
                                .foregroundStyle(MochiTheme.inkPrimary)
                                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                                        .stroke(MochiTheme.hairline, lineWidth: 0.5)
                                )
                        }
                        .disabled(state.isUnlocking)
                    }
                }
                .padding(.horizontal, 28)

                Spacer()

                Button {
                    isFieldFocused = false
                    showingImporter = true
                } label: {
                    Label("Import Vault from Files", systemImage: "folder")
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(MochiTheme.inkSecondary)
                        .padding(.vertical, 10)
                }
                .padding(.bottom, 24)
            }
        }
        .fileImporter(
            isPresented: $showingImporter,
            allowedContentTypes: [.data, .json, .item],
            allowsMultipleSelection: true
        ) { result in
            if case .success(let urls) = result {
                state.importVaultFiles(urls)
            }
        }
        .onAppear {
            state.refreshVaultAndStorageState()
        }
    }

    private func submitUnlock() {
        guard passphrase.count >= 6, !state.isUnlocking else { return }
        isFieldFocused = false
        let pw = passphrase
        passphrase = ""
        state.unlockVault(passphrase: pw)
    }
}
