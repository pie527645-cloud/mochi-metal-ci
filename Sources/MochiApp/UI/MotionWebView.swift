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
    @State private var showPreview = false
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

                if (isAnimated || isHTMLCanvas) && showPreview && !showCode {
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
                    if showCode {
                        showCode = false
                        showPreview = true
                    } else {
                        showCode = true
                    }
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
            } else if showPreview {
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
            } else {
                Button {
                    showPreview = true
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "play.rectangle")
                            .font(.subheadline)
                        Text("Tap to preview interactive visual")
                            .font(.caption.weight(.medium))
                    }
                    .foregroundStyle(MochiTheme.inkSecondary)
                    .frame(maxWidth: .infinity)
                    .frame(height: 64)
                }
                .buttonStyle(.plain)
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
        cfg.userContentController.add(context.coordinator, name: "mochiSize")

        let web = WKWebView(frame: .zero, configuration: cfg)
        web.navigationDelegate = context.coordinator
        web.isOpaque = false
        web.backgroundColor = .clear
        web.scrollView.backgroundColor = .clear
        web.scrollView.isScrollEnabled = false
        web.scrollView.bounces = false

        let coord = context.coordinator
        coord.lastNonce = resetNonce
        coord.lastHTML = html
        coord.lastPaused = isPaused
        coord.pendingHTML = html
        coord.rulesReady = false

        let blockNet = #"[{"trigger":{"url-filter":"^(https?|wss?|ftp|file):"},"action":{"type":"block"}}]"#
        if let ruleStore = WKContentRuleListStore.default() {
            ruleStore.compileContentRuleList(
                forIdentifier: "mochi-motion-block-net",
                encodedContentRuleList: blockNet
            ) { [weak web, weak coord] list, _ in
                DispatchQueue.main.async {
                    guard let web, let coord else { return }
                    guard let list else {
                        MotionWebRepresentable.showBlockedNotice(in: web, text: "Preview unavailable: sandbox rules failed to compile.")
                        return
                    }
                    web.configuration.userContentController.add(list)
                    coord.rulesReady = true
                    if let toLoad = coord.pendingHTML {
                        coord.pendingHTML = nil
                        web.loadHTMLString(toLoad, baseURL: nil)
                    }
                }
            }
        } else {
            MotionWebRepresentable.showBlockedNotice(in: web, text: "Preview unavailable: sandbox rules store missing.")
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
            lbl.leadingAnchor.constraint(equalTo: web.leadingAnchor, constant: 12),
            lbl.trailingAnchor.constraint(equalTo: web.trailingAnchor, constant: -12),
            lbl.centerYAnchor.constraint(equalTo: web.centerYAnchor),
        ])
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        let coord = context.coordinator
        coord.parent = self
        if coord.lastHTML != html || coord.lastNonce != resetNonce {
            coord.lastHTML = html
            coord.lastNonce = resetNonce
            coord.lastPaused = isPaused
            if coord.rulesReady {
                coord.pendingHTML = nil
                webView.loadHTMLString(html, baseURL: nil)
            } else {
                coord.pendingHTML = html
            }
        } else if coord.lastPaused != isPaused {
            coord.lastPaused = isPaused
            if coord.rulesReady {
                let js = "if(window.__mochiMotion){window.__mochiMotion.setPaused(\(isPaused ? "true" : "false"));}"
                webView.evaluateJavaScript(js, completionHandler: nil)
            }
        }
    }

    static func dismantleUIView(_ webView: WKWebView, coordinator: Coordinator) {
        webView.stopLoading()
        webView.configuration.userContentController.removeScriptMessageHandler(forName: "mochiSize")
    }

    final class Coordinator: NSObject, WKNavigationDelegate, WKScriptMessageHandler {
        var parent: MotionWebRepresentable
        var lastHTML = ""
        var lastNonce = 0
        var lastPaused = false
        var rulesReady = false
        var pendingHTML: String?

        init(parent: MotionWebRepresentable) {
            self.parent = parent
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            if lastPaused {
                webView.evaluateJavaScript(
                    "if(window.__mochiMotion){window.__mochiMotion.setPaused(true);}",
                    completionHandler: nil
                )
            }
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
