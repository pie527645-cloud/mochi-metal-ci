import Foundation
import WebKit

/// Isolated out-of-process JavaScript runner backed by an ephemeral hidden WKWebView.
/// Uses a one-shot continuation + DispatchWorkItem timer so infinite loops or huge allocations in WebContent
/// are terminated and the caller resumes cleanly after 15 seconds without blocking MainActor.
@MainActor
public enum RunJSSandbox {
    public static let timeoutSeconds: TimeInterval = 15.0
    public static let maxOutputChars = 32_768

    private final class ExecutionSession: NSObject, WKNavigationDelegate {
        var webView: WKWebView?
        private var selfRetain: ExecutionSession?
        private var finished = false
        private var timer: DispatchWorkItem?
        private var continuation: CheckedContinuation<String, Never>?
        private let runnerBody: String
        private let userCode: String
        private let files: [String: String]

        init(runnerBody: String, userCode: String, files: [String: String]) {
            self.runnerBody = runnerBody
            self.userCode = userCode
            self.files = files
        }

        func run() async -> String {
            self.selfRetain = self
            return await withCheckedContinuation { cont in
                self.continuation = cont
                let cfg = WKWebViewConfiguration()
                cfg.websiteDataStore = .nonPersistent()
                cfg.defaultWebpagePreferences.allowsContentJavaScript = true
                let blockRules = #"[{"trigger":{"url-filter":"^(https?|wss?|ftp|file):"},"action":{"type":"block"}}]"#
                guard let ruleStore = WKContentRuleListStore.default() else {
                    self.complete(with: "Error: Failed to initialize sandbox content blocker.")
                    return
                }
                ruleStore.compileContentRuleList(
                    forIdentifier: "mochi-runjs-block-net",
                    encodedContentRuleList: blockRules
                ) { [weak self] list, _ in
                    DispatchQueue.main.async {
                        guard let self, !self.finished else { return }
                        guard let list else {
                            self.complete(with: "Error: Failed to compile sandbox content blocker rules.")
                            return
                        }
                        cfg.userContentController.add(list)

                        let wv = WKWebView(frame: .zero, configuration: cfg)
                        wv.navigationDelegate = self
                        self.webView = wv

                        let timeoutWork = DispatchWorkItem { [weak self] in
                            self?.complete(with: "Error: JavaScript execution timed out after \(Int(RunJSSandbox.timeoutSeconds))s and was terminated.")
                        }
                        self.timer = timeoutWork
                        DispatchQueue.main.asyncAfter(deadline: .now() + RunJSSandbox.timeoutSeconds, execute: timeoutWork)

                        let sandboxHTML = """
                        <!DOCTYPE html>
                        <html>
                        <head>
                        <meta charset="utf-8">
                        <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval';">
                        </head>
                        <body></body>
                        </html>
                        """
                        wv.loadHTMLString(sandboxHTML, baseURL: nil)
                    }
                }
            }
        }

        private func complete(with result: String) {
            guard !finished else { return }
            finished = true
            timer?.cancel()
            timer = nil
            if let wv = webView {
                wv.stopLoading()
                wv.navigationDelegate = nil
                wv.loadHTMLString("", baseURL: nil)
                webView = nil
            }
            let cont = continuation
            continuation = nil
            selfRetain = nil
            cont?.resume(returning: result)
        }

        func webView(
            _ webView: WKWebView,
            decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            if let url = navigationAction.request.url, url.absoluteString == "about:blank" {
                decisionHandler(.allow)
                return
            }
            decisionHandler(.cancel)
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            guard !finished else { return }
            let args: [String: Any] = [
                "userCode": userCode,
                "filesMap": files,
            ]
            webView.callAsyncJavaScript(
                runnerBody,
                arguments: args,
                in: nil,
                in: .page
            ) { [weak self] result in
                DispatchQueue.main.async {
                    guard let self else { return }
                    switch result {
                    case .success(let value):
                        let text = (value as? String) ?? String(describing: value)
                        if text.count > RunJSSandbox.maxOutputChars {
                            self.complete(with: String(text.prefix(RunJSSandbox.maxOutputChars)) + "\n... (output truncated at \(RunJSSandbox.maxOutputChars) chars)")
                        } else {
                            self.complete(with: text)
                        }
                    case .failure(let err):
                        self.complete(with: "Error: \(err.localizedDescription)")
                    }
                }
            }
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
            complete(with: "Error: Sandbox load failed: \(error.localizedDescription)")
        }

        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
            complete(with: "Error: Sandbox load failed: \(error.localizedDescription)")
        }

        func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
            complete(with: "Error: JavaScript sandbox process terminated (memory or resource limit).")
        }
    }

    public static func execute(code: String, files: [String: String] = [:]) async -> String {
        let trimmed = code.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return "Error: JavaScript code is empty."
        }
        guard trimmed.utf8.count <= 256 * 1024 else {
            return "Error: JavaScript script exceeds 256 KB limit."
        }
        var sanitizedFiles: [String: String] = [:]
        var totalFileBytes = 0
        for (k, v) in files {
            guard !k.isEmpty, !k.contains(".."), !k.hasPrefix("/"), !k.contains("\\") else {
                return "Error: Invalid virtual file path in RunJSSandbox."
            }
            totalFileBytes += v.utf8.count
            guard totalFileBytes <= 1024 * 1024 else {
                return "Error: RunJSSandbox filesMap exceeds 1 MB cap."
            }
            sanitizedFiles[k] = v
        }

        let runnerBody = """
        const __logs = [];
        const __fmt = (v) => {
            if (typeof v === 'string') return v;
            try { return JSON.stringify(v); } catch (_) { return String(v); }
        };
        const console = {
            log: (...a) => __logs.push(a.map(__fmt).join(' ')),
            warn: (...a) => __logs.push('[warn] ' + a.map(__fmt).join(' ')),
            error: (...a) => __logs.push('[err] ' + a.map(__fmt).join(' ')),
        };
        const FILES = Object.freeze(filesMap || {});
        const readFile = (p) => {
            if (Object.prototype.hasOwnProperty.call(FILES, p)) return FILES[p];
            throw new Error('File not passed in files parameter: ' + p);
        };
        const listFiles = () => Object.keys(FILES);
        try {
            const __fn = new Function('console', 'FILES', 'readFile', 'listFiles', userCode);
            const __ret = __fn(console, FILES, readFile, listFiles);
            const out = [];
            if (__logs.length > 0) out.push(__logs.join('\\n'));
            if (__ret !== undefined) out.push('=> ' + __fmt(__ret));
            return out.length > 0 ? out.join('\\n') : 'ok (no output)';
        } catch (err) {
            const prefix = __logs.length > 0 ? __logs.join('\\n') + '\\n' : '';
            return prefix + 'Error: ' + (err && err.message ? err.message : String(err));
        }
        """

        let session = ExecutionSession(runnerBody: runnerBody, userCode: trimmed, files: sanitizedFiles)
        return await session.run()
    }
}
