import Foundation
import LocalAuthentication
import Security

/// Biometric Keychain storage so Face ID can unlock the stored passphrase when explicitly opted in.
public enum KeychainVaultHelper {
    private static let service = "com.mochi.local.vault"
    private static let account = "vault_passphrase"

    public static var canUseBiometrics: Bool {
        let ctx = LAContext()
        var err: NSError?
        return ctx.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &err)
    }

    public static func savePassphraseWithBiometry(_ passphrase: String) -> Bool {
        guard canUseBiometrics else { return false }
        deleteSavedPassphrase()
        guard let data = passphrase.data(using: .utf8),
              let access = SecAccessControlCreateWithFlags(
                  nil,
                  kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
                  .biometryCurrentSet,
                  nil
              ) else {
            return false
        }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecValueData as String: data,
            kSecAttrAccessControl as String: access,
        ]
        return SecItemAdd(query as CFDictionary, nil) == errSecSuccess
    }

    public static func hasSavedPassphrase() -> Bool {
        let ctx = LAContext()
        ctx.interactionNotAllowed = true
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecUseAuthenticationContext as String: ctx,
            kSecReturnAttributes as String: true,
        ]
        let status = SecItemCopyMatching(query as CFDictionary, nil)
        return status == errSecSuccess || status == errSecInteractionNotAllowed
    }

    public static func retrievePassphraseWithBiometry() async -> String? {
        let ctx = LAContext()
        ctx.localizedReason = "Unlock Mochi's encrypted vault"
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecUseAuthenticationContext as String: ctx,
            kSecReturnData as String: true,
        ]
        return await Task.detached(priority: .userInitiated) {
            var result: CFTypeRef?
            let status = SecItemCopyMatching(query as CFDictionary, &result)
            guard status == errSecSuccess, let data = result as? Data else {
                return nil
            }
            return String(data: data, encoding: .utf8)
        }.value
    }

    public static func deleteSavedPassphrase() {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        SecItemDelete(query as CFDictionary)
    }
}
