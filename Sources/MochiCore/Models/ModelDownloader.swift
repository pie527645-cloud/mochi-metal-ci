import CryptoKit
import Foundation

public struct DownloadProgress: Sendable {
    public let completedBytes: Int64
    public let totalBytes: Int64
    public let currentFile: String
    public let fileIndex: Int
    public let fileCount: Int

    public var fraction: Double {
        guard totalBytes > 0 else { return 0 }
        return min(1.0, Double(completedBytes) / Double(totalBytes))
    }
}

public enum ModelDownloadError: Error, LocalizedError {
    case badURL(String)
    case httpError(Int, String)
    case sizeMismatch(String, expected: Int64, actual: Int64)
    case hashMismatch(String)
    case missingCopySource(String)
    case insufficientSpace(needed: Int64, available: Int64)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .badURL(let s): return "Bad download URL: \(s)"
        case .httpError(let code, let file): return "HTTP \(code) downloading \(file)"
        case .sizeMismatch(let file, let expected, let actual): return "Size mismatch for \(file): expected \(expected), got \(actual)"
        case .hashMismatch(let file): return "SHA-256 verification failed for \(file)"
        case .missingCopySource(let src): return "Missing source file for copy: \(src)"
        case .insufficientSpace(let need, let avail):
            return String(format: "Need %.1f GB free, only %.1f GB available.", Double(need) / 1e9, Double(avail) / 1e9)
        case .cancelled:
            return "Download cancelled."
        }
    }
}

/// Chunked, resumable, streaming-verified downloader for multi-shard 4-bit Qwen4 NVFP4 models.
public actor ModelDownloader {
    private let customSession: URLSession?

    public init(session: URLSession? = nil) {
        self.customSession = session
    }

    public func download(
        manifest: ModelManifest,
        intoModelsRoot rootURL: URL,
        onProgress: @escaping @Sendable (DownloadProgress) -> Void
    ) async throws -> URL {
        try manifest.validate()
        let fm = FileManager.default
        try fm.createDirectory(at: rootURL, withIntermediateDirectories: true)

        let finalDir = rootURL.appendingPathComponent(manifest.folder, isDirectory: true)
        if Self.isCompleteModelFolder(finalDir, manifest: manifest) {
            onProgress(DownloadProgress(
                completedBytes: manifest.totalBytes,
                totalBytes: manifest.totalBytes,
                currentFile: "Ready",
                fileIndex: manifest.files.count,
                fileCount: manifest.files.count
            ))
            return finalDir
        }

        let partialDir = rootURL.appendingPathComponent("\(manifest.folder).partial", isDirectory: true)
        try fm.createDirectory(at: partialDir, withIntermediateDirectories: true)

        let existingPartialBytes = Self.verifiedOrExistingBytes(in: partialDir, manifest: manifest)
        let neededAdditional = max(0, manifest.totalBytes - existingPartialBytes + 512 * 1024 * 1024)
        if let vals = try? rootURL.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let avail = vals.volumeAvailableCapacityForImportantUsage,
           avail > 0, avail < neededAdditional {
            throw ModelDownloadError.insufficientSpace(needed: neededAdditional, available: avail)
        }

        var completedSoFar: Int64 = 0
        for (idx, file) in manifest.files.enumerated() {
            try Task.checkCancellation()
            let dest = partialDir.appendingPathComponent(file.path)
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)

            if let existingSize = Self.fileSize(dest),
               existingSize == file.size,
               (try? Self.streamingSHA256(dest)) == file.sha256.lowercased() {
                completedSoFar += file.size
                onProgress(DownloadProgress(
                    completedBytes: completedSoFar,
                    totalBytes: manifest.totalBytes,
                    currentFile: file.path,
                    fileIndex: idx + 1,
                    fileCount: manifest.files.count
                ))
                continue
            }

            let partURL = dest.appendingPathExtension("part")
            try await downloadFileChunkedWithResume(
                file: file,
                manifest: manifest,
                partURL: partURL,
                baseCompleted: completedSoFar,
                fileIndex: idx + 1,
                onProgress: onProgress
            )

            guard let actualSize = Self.fileSize(partURL), actualSize == file.size else {
                let actual = Self.fileSize(partURL) ?? -1
                try? fm.removeItem(at: partURL)
                throw ModelDownloadError.sizeMismatch(file.path, expected: file.size, actual: actual)
            }
            let digest = try Self.streamingSHA256(partURL)
            guard digest == file.sha256.lowercased() else {
                try? fm.removeItem(at: partURL)
                throw ModelDownloadError.hashMismatch(file.path)
            }
            if fm.fileExists(atPath: dest.path) {
                try fm.removeItem(at: dest)
            }
            try fm.moveItem(at: partURL, to: dest)
            completedSoFar += file.size
        }

        for copy in manifest.copies {
            let src = partialDir.appendingPathComponent(copy.from)
            let dst = partialDir.appendingPathComponent(copy.path)
            guard fm.fileExists(atPath: src.path) else {
                throw ModelDownloadError.missingCopySource(copy.from)
            }
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fm.fileExists(atPath: dst.path) {
                try fm.removeItem(at: dst)
            }
            try fm.copyItem(at: src, to: dst)
        }

        if fm.fileExists(atPath: finalDir.path) {
            try fm.removeItem(at: finalDir)
        }
        try fm.moveItem(at: partialDir, to: finalDir)
        return finalDir
    }

    private func downloadFileChunkedWithResume(
        file: ManifestFile,
        manifest: ModelManifest,
        partURL: URL,
        baseCompleted: Int64,
        fileIndex: Int,
        onProgress: @escaping @Sendable (DownloadProgress) -> Void
    ) async throws {
        guard let url = manifest.downloadURL(for: file) else {
            throw ModelDownloadError.badURL(file.path)
        }
        let fm = FileManager.default
        var existingBytes = Self.fileSize(partURL) ?? 0
        if existingBytes > file.size {
            try? fm.removeItem(at: partURL)
            existingBytes = 0
        }
        if existingBytes == file.size {
            return
        }

        var req = URLRequest(url: url)
        if existingBytes > 0 {
            req.setValue("bytes=\(existingBytes)-", forHTTPHeaderField: "Range")
        }

        if let s = customSession {
            let (tmpURL, response) = try await s.download(for: req)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                let code = (response as? HTTPURLResponse)?.statusCode ?? -1
                throw ModelDownloadError.httpError(code, file.path)
            }
            if fm.fileExists(atPath: partURL.path) { try? fm.removeItem(at: partURL) }
            try fm.moveItem(at: tmpURL, to: partURL)
            onProgress(DownloadProgress(
                completedBytes: baseCompleted + file.size,
                totalBytes: manifest.totalBytes,
                currentFile: file.path,
                fileIndex: fileIndex,
                fileCount: manifest.files.count
            ))
            return
        }

        let delegate = ChunkedStreamDelegate(
            file: file,
            manifest: manifest,
            partURL: partURL,
            existingBytes: existingBytes,
            baseCompleted: baseCompleted,
            fileIndex: fileIndex,
            onProgress: onProgress
        )
        try await delegate.run(request: req)
    }

    public static func isCompleteModelFolder(_ dir: URL, manifest: ModelManifest) -> Bool {
        let fm = FileManager.default
        for f in manifest.files {
            let p = dir.appendingPathComponent(f.path)
            guard let sz = fileSize(p), sz == f.size else { return false }
        }
        for c in manifest.copies {
            let p = dir.appendingPathComponent(c.path)
            guard fm.fileExists(atPath: p.path) else { return false }
        }
        return true
    }

    public static func verifiedOrExistingBytes(in dir: URL, manifest: ModelManifest) -> Int64 {
        var total: Int64 = 0
        for f in manifest.files {
            let p = dir.appendingPathComponent(f.path)
            if let sz = fileSize(p) {
                total += sz
            } else if let psz = fileSize(p.appendingPathExtension("part")) {
                total += psz
            }
        }
        return total
    }

    public static func fileSize(_ url: URL) -> Int64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let num = attrs[.size] as? NSNumber else {
            return nil
        }
        return num.int64Value
    }

    public static func streamingSHA256(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = CryptoKit.SHA256()
        while autoreleasepool(invoking: {
            guard let chunk = try? handle.read(upToCount: 1_048_576), !chunk.isEmpty else {
                return false
            }
            hasher.update(data: chunk)
            return true
        }) {}
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}

/// Native multi-kilobyte `URLSessionDataDelegate` stream writer replacing per-byte AsyncSequence overhead.
private final class ChunkedStreamDelegate: NSObject, URLSessionDataDelegate {
    private let file: ManifestFile
    private let manifest: ModelManifest
    private let partURL: URL
    private let existingBytes: Int64
    private let baseCompleted: Int64
    private let fileIndex: Int
    private let onProgress: @Sendable (DownloadProgress) -> Void

    private var handle: FileHandle?
    private var written: Int64 = 0
    private var lastEmit: Int64 = 0
    private var continuation: CheckedContinuation<Void, Error>?
    private var session: URLSession?
    private var finished = false

    init(
        file: ManifestFile,
        manifest: ModelManifest,
        partURL: URL,
        existingBytes: Int64,
        baseCompleted: Int64,
        fileIndex: Int,
        onProgress: @escaping @Sendable (DownloadProgress) -> Void
    ) {
        self.file = file
        self.manifest = manifest
        self.partURL = partURL
        self.existingBytes = existingBytes
        self.baseCompleted = baseCompleted
        self.fileIndex = fileIndex
        self.onProgress = onProgress
    }

    func run(request: URLRequest) async throws {
        let cfg = URLSessionConfiguration.default
        cfg.waitsForConnectivity = true
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 60 * 60 * 6
        let s = URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
        self.session = s
        let task = s.dataTask(with: request)
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                self.continuation = cont
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            finish(.failure(ModelDownloadError.httpError(-1, file.path)))
            completionHandler(.cancel)
            return
        }
        let fm = FileManager.default
        let isResume: Bool
        if http.statusCode == 206 {
            isResume = existingBytes > 0
            written = isResume ? existingBytes : 0
        } else if http.statusCode == 200 {
            if fm.fileExists(atPath: partURL.path) { try? fm.removeItem(at: partURL) }
            written = 0
            isResume = false
        } else {
            finish(.failure(ModelDownloadError.httpError(http.statusCode, file.path)))
            completionHandler(.cancel)
            return
        }

        if !isResume {
            fm.createFile(atPath: partURL.path, contents: nil)
        }
        do {
            let h = try FileHandle(forWritingTo: partURL)
            if isResume { try h.seekToEnd() }
            self.handle = h
            self.lastEmit = written
            completionHandler(.allow)
        } catch {
            finish(.failure(error))
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard let handle else { return }
        do {
            try handle.write(contentsOf: data)
            written += Int64(data.count)
            if written - lastEmit >= 4 * 1024 * 1024 {
                lastEmit = written
                onProgress(DownloadProgress(
                    completedBytes: baseCompleted + written,
                    totalBytes: manifest.totalBytes,
                    currentFile: file.path,
                    fileIndex: fileIndex,
                    fileCount: manifest.files.count
                ))
            }
        } catch {
            dataTask.cancel()
            finish(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let err = error as? URLError, err.code == .cancelled {
            finish(.failure(CancellationError()))
        } else if let error {
            finish(.failure(error))
        } else {
            onProgress(DownloadProgress(
                completedBytes: baseCompleted + written,
                totalBytes: manifest.totalBytes,
                currentFile: file.path,
                fileIndex: fileIndex,
                fileCount: manifest.files.count
            ))
            finish(.success(()))
        }
    }

    private func finish(_ result: Result<Void, Error>) {
        guard !finished else { return }
        finished = true
        try? handle?.close()
        handle = nil
        session?.invalidateAndCancel()
        session = nil
        continuation?.resume(with: result)
        continuation = nil
    }
}
