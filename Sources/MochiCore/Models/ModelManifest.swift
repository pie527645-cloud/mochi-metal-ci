import Foundation

public struct ManifestLicense: Codable, Equatable {
    public let id: String
    public let name: String
    public let url: String
}

public struct ManifestFile: Codable, Equatable {
    public let path: String
    public let size: Int64
    public let sha256: String

    public var isValidHexDigest: Bool {
        sha256.count == 64 && sha256.allSatisfy { ("0"..."9").contains($0) || ("a"..."f").contains($0) || ("A"..."F").contains($0) }
    }
}

public struct ManifestCopy: Codable, Equatable {
    public let path: String
    public let from: String
}

public struct ModelManifest: Codable, Equatable {
    public let schema: Int
    public let family: String
    public let name: String
    public let folder: String
    public let repo: String
    public let revision: String
    public let license: ManifestLicense
    public let attribution: [String]
    public let totalBytes: Int64
    public let files: [ManifestFile]
    public let copies: [ManifestCopy]

    public static func load(from url: URL) throws -> ModelManifest {
        let data = try Data(contentsOf: url)
        let manifest = try JSONDecoder().decode(ModelManifest.self, from: data)
        try manifest.validate()
        return manifest
    }

    public func validate() throws {
        guard schema == 1 else {
            throw ManifestError.invalid("Unsupported manifest schema \(schema)")
        }
        guard revision.count == 40,
              revision.allSatisfy({ ("0"..."9").contains($0) || ("a"..."f").contains($0) }) else {
            throw ManifestError.invalid("Manifest must pin a full 40-char commit hash.")
        }
        guard !files.isEmpty else {
            throw ManifestError.invalid("Manifest contains no files.")
        }
        for file in files {
            guard !file.path.contains(".."), !file.path.hasPrefix("/"),
                  file.size > 0, file.isValidHexDigest else {
                throw ManifestError.invalid("Invalid file entry: \(file.path)")
            }
        }
    }

    public static let solo763BModelID = "DeepSeek-V4.1-Flash-1214"
    public static let solo763BParamsB: Double = 763.21
    public static let solo763BVocabSize: Int = 129_280
    public static let solo763BRoutedExpertsPerLayer: Int = 512
    public static let solo763BCedvqBpw: Double = 0.576
    public static let solo763BModelBytes: Int64 = 56_580_000_000
    public static let solo763BTotalFootprintBytes: Int64 = 58_200_000_000
    public static let solo763BPhoneZimBytes: Int64 = 0
    public static let solo763BJetsamCapMiB: Int = 6_635

    public func isUnifiedSolo763BManifest() -> Bool {
        let low = name.lowercased()
        let matchesID = low.contains("deepseek-v4.1-flash-1214") || folder.lowercased().contains("deepseek-v4.1-flash-1214")
        return matchesID && totalBytes >= 50_000_000_000 && totalBytes <= 62_000_000_000
    }

    public func downloadURL(for file: ManifestFile) -> URL? {
        guard let encodedPath = file.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) else {
            return nil
        }
        return URL(string: "https://huggingface.co/\(repo)/resolve/\(revision)/\(encodedPath)")
    }
}

public enum ManifestError: Error, LocalizedError {
    case invalid(String)

    public var errorDescription: String? {
        switch self {
        case .invalid(let msg): return msg
        }
    }
}
