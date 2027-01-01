import CryptoKit
import Foundation

public enum ScryptError: Error, LocalizedError {
    case invalidParameters
    case outOfMemory

    public var errorDescription: String? {
        switch self {
        case .invalidParameters:
            return "Unsupported scrypt parameters."
        case .outOfMemory:
            return "Not enough memory to verify vault passphrase."
        }
    }
}

/// RFC 7914 scrypt implementation compatible with PyCryptodome `Crypto.Protocol.KDF.scrypt`.
public enum Scrypt {
    public static let allowedN: Set<Int> = [16, 1024, 16384, 32768, 65536, 131072, 262144]
    public static let maxMemoryBytes: Int64 = 128 * 1024 * 1024

    public static func deriveKey(
        password: Data,
        salt: Data,
        n: Int,
        r: Int,
        p: Int,
        dkLen: Int = 32
    ) throws -> Data {
        guard n >= 2, (n & (n - 1)) == 0, allowedN.contains(n),
              r >= 1, r <= 16,
              p >= 1, p <= 16,
              dkLen >= 1, dkLen <= 4096 else {
            throw ScryptError.invalidParameters
        }
        let memBytes = Int64(n) * 128 * Int64(r)
        guard memBytes > 0, memBytes <= maxMemoryBytes else {
            throw ScryptError.invalidParameters
        }

        let blockBytes = 128 * r
        let totalInitBytes = p * blockBytes
        var b = pbkdf2SHA256Iterations1(password: password, salt: salt, dkLen: totalInitBytes)

        let blockWords = 32 * r
        let vWords = n * blockWords
        guard let v = UnsafeMutablePointer<UInt32>.allocate(capacity: vWords) as UnsafeMutablePointer<UInt32>? else {
            throw ScryptError.outOfMemory
        }
        defer {
            v.initialize(repeating: 0, count: vWords)
            v.deallocate()
        }

        let xy = UnsafeMutablePointer<UInt32>.allocate(capacity: blockWords * 2 + 16)
        defer {
            xy.initialize(repeating: 0, count: blockWords * 2 + 16)
            xy.deallocate()
        }

        b.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            let wordPtr = base.assumingMemoryBound(to: UInt32.self)
            for i in 0..<p {
                let slicePtr = wordPtr.advanced(by: i * blockWords)
                // On little-endian ARM64/x86_64, UInt32 memory order matches LE bytes,
                // keep explicit byte-swap guard on big-endian hosts.
                if CFByteOrderGetCurrent() != CFByteOrderLittleEndian.rawValue {
                    for w in 0..<blockWords {
                        slicePtr[w] = slicePtr[w].littleEndian
                    }
                }
                roMix(b: slicePtr, r: r, n: n, v: v, xy: xy)
                if CFByteOrderGetCurrent() != CFByteOrderLittleEndian.rawValue {
                    for w in 0..<blockWords {
                        slicePtr[w] = slicePtr[w].littleEndian
                    }
                }
            }
        }

        return pbkdf2SHA256Iterations1(password: password, salt: b, dkLen: dkLen)
    }

    /// RFC 7914 uses PBKDF2-HMAC-SHA256 with c = 1, which simplifies exactly to HMAC-SHA256(P, S || BE32(i)).
    private static func pbkdf2SHA256Iterations1(password: Data, salt: Data, dkLen: Int) -> Data {
        let key = SymmetricKey(data: password)
        var out = Data()
        out.reserveCapacity(dkLen + 32)
        let blockCount = (dkLen + 31) / 32
        var msg = Data()
        msg.reserveCapacity(salt.count + 4)

        for index in 1...blockCount {
            msg.removeAll(keepingCapacity: true)
            msg.append(salt)
            var be = UInt32(index).bigEndian
            withUnsafeBytes(of: &be) { msg.append(contentsOf: $0) }
            let mac = HMAC<SHA256>.authenticationCode(for: msg, using: key)
            out.append(contentsOf: mac)
        }
        return Data(out.prefix(dkLen))
    }

    @inline(__always)
    private static func salsa20_8(_ b: UnsafeMutablePointer<UInt32>) {
        var x0 = b[0], x1 = b[1], x2 = b[2], x3 = b[3]
        var x4 = b[4], x5 = b[5], x6 = b[6], x7 = b[7]
        var x8 = b[8], x9 = b[9], x10 = b[10], x11 = b[11]
        var x12 = b[12], x13 = b[13], x14 = b[14], x15 = b[15]

        @inline(__always)
        func rotl(_ a: UInt32, _ shift: UInt32) -> UInt32 {
            (a << shift) | (a >> (32 - shift))
        }

        for _ in 0..<4 {
            // Odd round (columns)
            x4 ^= rotl(x0 &+ x12, 7);   x8 ^= rotl(x4 &+ x0, 9)
            x12 ^= rotl(x8 &+ x4, 13);  x0 ^= rotl(x12 &+ x8, 18)

            x9 ^= rotl(x5 &+ x1, 7);    x13 ^= rotl(x9 &+ x5, 9)
            x1 ^= rotl(x13 &+ x9, 13);  x5 ^= rotl(x1 &+ x13, 18)

            x14 ^= rotl(x10 &+ x6, 7);  x2 ^= rotl(x14 &+ x10, 9)
            x6 ^= rotl(x2 &+ x14, 13);  x10 ^= rotl(x6 &+ x2, 18)

            x3 ^= rotl(x15 &+ x11, 7);  x7 ^= rotl(x3 &+ x15, 9)
            x11 ^= rotl(x7 &+ x3, 13);  x15 ^= rotl(x11 &+ x7, 18)

            // Even round (rows)
            x1 ^= rotl(x0 &+ x3, 7);    x2 ^= rotl(x1 &+ x0, 9)
            x3 ^= rotl(x2 &+ x1, 13);   x0 ^= rotl(x3 &+ x2, 18)

            x6 ^= rotl(x5 &+ x4, 7);    x7 ^= rotl(x6 &+ x5, 9)
            x4 ^= rotl(x7 &+ x6, 13);   x5 ^= rotl(x4 &+ x7, 18)

            x11 ^= rotl(x10 &+ x9, 7);  x8 ^= rotl(x11 &+ x10, 9)
            x9 ^= rotl(x8 &+ x11, 13);  x10 ^= rotl(x9 &+ x8, 18)

            x12 ^= rotl(x15 &+ x14, 7); x13 ^= rotl(x12 &+ x15, 9)
            x14 ^= rotl(x13 &+ x12, 13);x15 ^= rotl(x14 &+ x13, 18)
        }

        b[0] = b[0] &+ x0;   b[1] = b[1] &+ x1;   b[2] = b[2] &+ x2;   b[3] = b[3] &+ x3
        b[4] = b[4] &+ x4;   b[5] = b[5] &+ x5;   b[6] = b[6] &+ x6;   b[7] = b[7] &+ x7
        b[8] = b[8] &+ x8;   b[9] = b[9] &+ x9;   b[10] = b[10] &+ x10; b[11] = b[11] &+ x11
        b[12] = b[12] &+ x12; b[13] = b[13] &+ x13; b[14] = b[14] &+ x14; b[15] = b[15] &+ x15
    }

    @inline(__always)
    private static func blockMix(
        _ b: UnsafeMutablePointer<UInt32>,
        _ y: UnsafeMutablePointer<UInt32>,
        _ x: UnsafeMutablePointer<UInt32>,
        r: Int
    ) {
        let twoR = 2 * r
        x.update(from: b.advanced(by: (twoR - 1) * 16), count: 16)

        for i in 0..<twoR {
            let bi = b.advanced(by: i * 16)
            for k in 0..<16 {
                x[k] ^= bi[k]
            }
            salsa20_8(x)
            let destOffset = (i & 1 == 0) ? (i / 2) * 16 : (r + i / 2) * 16
            y.advanced(by: destOffset).update(from: x, count: 16)
        }
        b.update(from: y, count: twoR * 16)
    }

    private static func roMix(
        b: UnsafeMutablePointer<UInt32>,
        r: Int,
        n: Int,
        v: UnsafeMutablePointer<UInt32>,
        xy: UnsafeMutablePointer<UInt32>
    ) {
        let words = 32 * r
        let x = xy
        let y = xy.advanced(by: words)
        let scratch = xy.advanced(by: words * 2)
        x.update(from: b, count: words)

        for i in 0..<n {
            v.advanced(by: i * words).update(from: x, count: words)
            blockMix(x, y, scratch, r: r)
        }

        let mask = UInt64(n - 1)
        for _ in 0..<n {
            let j = Int(UInt64(x[words - 16]) & mask)
            let vj = v.advanced(by: j * words)
            for k in 0..<words {
                x[k] ^= vj[k]
            }
            blockMix(x, y, scratch, r: r)
        }

        b.update(from: x, count: words)
    }
}
