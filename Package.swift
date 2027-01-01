// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MochiCore",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "MochiCore",
            targets: ["MochiCore"]
        ),
    ],
    targets: [
        .target(
            name: "MochiCore",
            path: "Sources/MochiCore"
        ),
        .testTarget(
            name: "MochiCoreTests",
            dependencies: ["MochiCore"],
            path: "Tests/MochiCoreTests"
        ),
    ]
)
