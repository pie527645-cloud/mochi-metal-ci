import MochiCore
import SwiftUI
import UIKit
import WebKit

public struct MotionCardView: View {
    public let rawMarkup: String
    public let isAnimated: Bool
    public let isHTMLCanvas: Bool

    @State private var isPaused = false
    @State private var showCode = false
    @State private var copied = false
    @State private var resetNonce = 0
    @State private var dynamicHeight: CGFloat

    public init(rawMarkup: String, isAnimated: Bool = false, isHTMLCanvas: Bool = false) {
        self.rawMarkup = rawMarkup
        self.isAnimated = isAnimated
        self.isHTMLCanvas = isHTMLCanvas
        let initialH: CGFloat
        if isHTMLCanvas {
            initialH = 260
        } else if let ratio = Sanitizer.svgAspectRatio(from: rawMarkup), ratio > 0 {
            let estimatedWidth: CGFloat = 330
            initialH = min(440, max(120, estimatedWidth / CGFloat(ratio) + 16))
        } else {
            initialH = 240
        }
        _dynamicHeight = State(initialValue: initialH)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 12) {
                Text(isHTMLCanvas ? "Canvas" : "SVG")
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(MochiTheme.inkSecondary)

                Spacer()

                if isAnimated || isHTMLCanvas {
                    Button {
                        isPaused.toggle()
                    } label: {
                        Image(systemName: isPaused ? "play.fill" : "pause.fill")
                            .font(.caption)
                            .foregroundStyle(MochiTheme.inkSecondary)
                            .frame(width: 28, height: 24)
                    }
                    .buttonStyle(.plain)

                    Button {
                        isPaused = false
                        resetNonce += 1
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.caption)
                            .foregroundStyle(MochiTheme.inkSecondary)
                            .frame(width: 28, height: 24)
                    }
                    .buttonStyle(.plain)
                }

                Button {
                    showCode.toggle()
                } label: {
                    Image(systemName: showCode ? "photo" : "chevron.left.forwardslash.chevron.right")
                        .font(.caption)
                        .foregroundStyle(MochiTheme.inkSecondary)
                        .frame(width: 28, height: 24)
                }
                .buttonStyle(.plain)

                Button {
                    UIPasteboard.general.string = rawMarkup
                    copied = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copied = false
                    }
                } label: {
                    Image(systemName: copied ? "checkmark" : "doc.on.doc")
                        .font(.caption)
                        .foregroundStyle(copied ? MochiTheme.inkPrimary : MochiTheme.inkSecondary)
                        .frame(width: 28, height: 24)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)

            Divider().overlay(MochiTheme.hairline)

            if showCode {
                ScrollView(.horizontal, showsIndicators: true) {
                    Text(rawMarkup)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(MochiTheme.inkPrimary)
                        .textSelection(.enabled)
                        .padding(12)
                }
                .frame(maxHeight: 280)
            } else {
                MotionWebRepresentable(
                    html: Sanitizer.buildSandboxedMotionHTML(
                        from: rawMarkup,
                        backgroundHex: "#121214",
                        textHex: "#F2F2F4"
                    ),
                    isPaused: isPaused,
                    resetNonce: resetNonce,
                    dynamicHeight: $dynamicHeight
                )
                .frame(height: dynamicHeight)
            }
        }
        .background(MochiTheme.codeSurface)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(MochiTheme.hairline, lineWidth: 0.5)
        )
    }
}

private struct MotionWebRepresentable: UIViewRepresentable {
    let html: String
    let isPaused: Bool
    let resetNonce: Int
    @Binding var dynamicHeight: CGFloat

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .nonPersistent()
        cfg.defaultWebpagePreferences.allowsContentJavaScript = true
        let blockNet = #"[{"trigger":{"url-filter":"^(https?|wss?|ftp|file):"},"action":{"type":"block"}}]"#
        WKContentRuleListStore.default()?.compileContentRuleList(
            forIdentifier: "mochi-motion-block-net",
            encodedContentRuleList: blockNet
        ) { list, _ in
            if let list { cfg.userContentController.add(list) }
        }
        cfg.userContentController.add(context.coordinator, name: "mochiSize")

        let web = WKWebView(frame: .zero, configuration: cfg)
        web.navigationDelegate = context.coordinator
        web.isOpaque = false
        web.backgroundColor = .clear
        web.scrollView.backgroundColor = .clear
        web.scrollView.isScrollEnabled = false
        web.scrollView.bounces = false

        context.coordinator.lastNonce = resetNonce
        context.coordinator.lastHTML = html
        context.coordinator.lastPaused = isPaused
        web.loadHTMLString(html, baseURL: nil)
        return web
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        context.coordinator.parent = self
        if context.coordinator.lastHTML != html || context.coordinator.lastNonce != resetNonce {
            context.coordinator.lastHTML = html
            context.coordinator.lastNonce = resetNonce
            context.coordinator.lastPaused = isPaused
            webView.loadHTMLString(html, baseURL: nil)
        } else if context.coordinator.lastPaused != isPaused {
            context.coordinator.lastPaused = isPaused
            let js = "if(window.__mochiMotion){window.__mochiMotion.setPaused(\(isPaused ? "true" : "false"));}"
            webView.evaluateJavaScript(js, completionHandler: nil)
        }
    }

    static func dismantleUIView(_ webView: WKWebView, coordinator: Coordinator) {
        webView.configuration.userContentController.removeScriptMessageHandler(forName: "mochiSize")
    }

    final class Coordinator: NSObject, WKNavigationDelegate, WKScriptMessageHandler {
        var parent: MotionWebRepresentable
        var lastHTML = ""
        var lastNonce = 0
        var lastPaused = false

        init(parent: MotionWebRepresentable) {
            self.parent = parent
        }

        func webView(
            _ webView: WKWebView,
            decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            if let url = navigationAction.request.url,
               url.absoluteString == "about:blank",
               navigationAction.navigationType == .other {
                decisionHandler(.allow)
                return
            }
            decisionHandler(.cancel)
        }

        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            guard message.name == "mochiSize", let num = message.body as? NSNumber else { return }
            let clamped = min(560, max(96, CGFloat(num.doubleValue)))
            DispatchQueue.main.async {
                if abs(self.parent.dynamicHeight - clamped) > 4 {
                    self.parent.dynamicHeight = clamped
                }
            }
        }
    }
}
