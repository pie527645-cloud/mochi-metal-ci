import SwiftUI

@main
struct MochiApp: App {
    @StateObject private var state = AppState()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            Group {
                if state.isUnlocked {
                    ChatView(state: state)
                } else {
                    LockView(state: state)
                }
            }
            .tint(MochiTheme.inkPrimary)
            .preferredColorScheme(.dark)
            .onChange(of: scenePhase) { _, phase in
                state.handleScenePhaseChange(phase)
            }
        }
    }
}
