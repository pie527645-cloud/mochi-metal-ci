import SwiftUI

/// Pure monochrome obsidian and graphite palette (zero blue accents or neon chrome).
public enum MochiTheme {
    public static let canvas = Color(red: 0.039, green: 0.039, blue: 0.043)          // #0A0A0B
    public static let drawer = Color(red: 0.055, green: 0.055, blue: 0.063)          // #0E0E10
    public static let codeSurface = Color(red: 0.071, green: 0.071, blue: 0.078)     // #121214
    public static let surface = Color(red: 0.086, green: 0.086, blue: 0.094)         // #161618
    public static let userBubble = Color(red: 0.110, green: 0.110, blue: 0.125)      // #1C1C20
    public static let surfaceElevated = Color(red: 0.133, green: 0.133, blue: 0.149) // #222226
    public static let hairline = Color(red: 0.173, green: 0.173, blue: 0.188)        // #2C2C30

    public static let inkPrimary = Color(red: 0.949, green: 0.949, blue: 0.957)      // #F2F2F4
    public static let inkSecondary = Color(red: 0.557, green: 0.557, blue: 0.576)    // #8E8E93
    public static let inkTertiary = Color(red: 0.388, green: 0.388, blue: 0.400)     // #636366

    public static let actionFill = Color(red: 0.929, green: 0.929, blue: 0.937)      // #EDEDEF
    public static let actionInk = Color(red: 0.039, green: 0.039, blue: 0.043)       // #0A0A0B

    public static let mutedSuccess = Color(red: 0.518, green: 0.663, blue: 0.549)    // #84A98C (Settings only)
    public static let warn = Color(red: 0.784, green: 0.608, blue: 0.329)            // #C89B54
    public static let destructive = Color(red: 0.898, green: 0.325, blue: 0.294)     // #E5534B
}
