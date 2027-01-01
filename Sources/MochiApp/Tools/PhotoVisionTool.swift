import Foundation
import ImageIO
import UIKit
import Vision

/// On-device Apple Vision multilingual OCR (spatial top-to-bottom / left-to-right reading order) + scene tagging.
public enum PhotoVisionTool {
    private struct PositionedText {
        let text: String
        let box: CGRect // Vision normalized coordinates (origin bottom-left)
    }

    public static func analyze(imageData: Data, includeCoordinates: Bool = false) async -> String {
        guard let original = UIImage(data: imageData) else {
            return "Unable to decode image."
        }
        let cgOrientation = cgPropertyOrientation(for: original.imageOrientation)
        let origW = Int(original.size.width * original.scale)
        let origH = Int(original.size.height * original.scale)
        let isLikelyScreenshot = (origW >= 700 && origH >= 700)
        let maxDim = isLikelyScreenshot ? 2400 : 1800
        let scaled = downsampleIfNeeded(imageData: imageData, maxPixelDimension: maxDim) ?? original.cgImage
        guard let cgImage = scaled else {
            return "Unable to decode image."
        }

        return await Task.detached(priority: .userInitiated) {
            var parts: [String] = []
            let aspectTag = origH > origW ? "portrait" : (origW > origH ? "landscape" : "square")
            parts.append("Image: \(origW)x\(origH) (\(aspectTag))")

            let classifyReq = VNClassifyImageRequest()
            let textReq = VNRecognizeTextRequest()
            textReq.recognitionLevel = .accurate
            textReq.usesLanguageCorrection = true
            textReq.automaticallyDetectsLanguage = true

            let handler = VNImageRequestHandler(cgImage: cgImage, orientation: cgOrientation, options: [:])
            do {
                try handler.perform([classifyReq, textReq])
                if let obs = classifyReq.results {
                    let top = obs.filter { $0.confidence >= 0.28 }.prefix(5).map {
                        "\($0.identifier) (\(Int($0.confidence * 100))%)"
                    }
                    if !top.isEmpty {
                        parts.append("Visual labels: " + top.joined(separator: ", "))
                    }
                }
                if let textObs = textReq.results, !textObs.isEmpty {
                    let ordered = formatReadingOrder(
                        textObs,
                        imageWidth: origW,
                        imageHeight: origH,
                        includeCoordinates: includeCoordinates
                    )
                    if !ordered.isEmpty {
                        parts.append("Recognized screen/image text (top-to-bottom reading order):\n" + String(ordered.prefix(3600)))
                    }
                }
            } catch {
                return "Vision analysis error: \(error.localizedDescription)"
            }

            if parts.count <= 1 {
                return "Image loaded (\(origW)x\(origH)), no readable text or clear objects detected."
            }
            return parts.joined(separator: "\n\n")
        }.value
    }

    private static func formatReadingOrder(
        _ observations: [VNRecognizedTextObservation],
        imageWidth: Int,
        imageHeight: Int,
        includeCoordinates: Bool
    ) -> String {
        let blocks: [PositionedText] = observations.compactMap { obs in
            guard let cand = obs.topCandidates(1).first else { return nil }
            let clean = cand.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !clean.isEmpty else { return nil }
            return PositionedText(text: clean, box: obs.boundingBox)
        }
        guard !blocks.isEmpty else { return "" }

        let avgHeight = blocks.reduce(CGFloat(0)) { $0 + $1.box.height } / CGFloat(blocks.count)
        let rowThreshold = max(0.014, min(0.035, avgHeight * 0.65))

        // Sort top-to-bottom (higher midY is higher on screen in Vision normalized coords).
        let sortedByY = blocks.sorted { $0.box.midY > $1.box.midY }
        var rows: [[PositionedText]] = []
        for b in sortedByY {
            if let lastRow = rows.last,
               let anchor = lastRow.first,
               abs(anchor.box.midY - b.box.midY) <= rowThreshold {
                rows[rows.count - 1].append(b)
            } else {
                rows.append([b])
            }
        }

        var lines: [String] = []
        for row in rows {
            let orderedRow = row.sorted { $0.box.minX < $1.box.minX }
            if includeCoordinates {
                let items = orderedRow.map { item -> String in
                    let mx = Double(item.box.midX); let my = Double(item.box.midY)
                    let rx = (mx.isFinite && imageWidth > 0) ? Int((max(0.0, min(1.0, mx)) * Double(imageWidth)).rounded(.toNearestOrEven)) : 0
                    let ry = (my.isFinite && imageHeight > 0) ? Int(((1.0 - max(0.0, min(1.0, my))) * Double(imageHeight)).rounded(.toNearestOrEven)) : 0
                    let px = max(0, min(max(0, imageWidth - 1), rx))
                    let py = max(0, min(max(0, imageHeight - 1), ry))
                    return "\(item.text) @(\(px),\(py))"
                }
                lines.append(items.joined(separator: " | "))
            } else {
                lines.append(orderedRow.map(\.text).joined(separator: "  "))
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func downsampleIfNeeded(imageData: Data, maxPixelDimension: Int) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(imageData as CFData, [kCGImageSourceShouldCache: false] as CFDictionary) else {
            return nil
        }
        if let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let w = props[kCGImagePropertyPixelWidth] as? Int,
           let h = props[kCGImagePropertyPixelHeight] as? Int,
           max(w, h) <= maxPixelDimension {
            return CGImageSourceCreateImageAtIndex(source, 0, nil)
        }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceCreateThumbnailWithTransform: false,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelDimension,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }

    private static func cgPropertyOrientation(for orientation: UIImage.Orientation) -> CGImagePropertyOrientation {
        switch orientation {
        case .up: return .up
        case .down: return .down
        case .left: return .left
        case .right: return .right
        case .upMirrored: return .upMirrored
        case .downMirrored: return .downMirrored
        case .leftMirrored: return .leftMirrored
        case .rightMirrored: return .rightMirrored
        @unknown default: return .up
        }
    }
}
