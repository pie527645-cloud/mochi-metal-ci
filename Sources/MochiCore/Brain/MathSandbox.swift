import Foundation
import JavaScriptCore

/// Sandboxed JavaScript math, statistics, and numeric solver backed by Apple JavaScriptCore.
public enum MathSandbox {
    private static let preludeJS = """
    const PI = Math.PI, E = Math.E;
    const sin = Math.sin, cos = Math.cos, tan = Math.tan;
    const asin = Math.asin, acos = Math.acos, atan = Math.atan, atan2 = Math.atan2;
    const sqrt = Math.sqrt, cbrt = Math.cbrt, pow = Math.pow;
    const log = Math.log, log10 = Math.log10, log2 = Math.log2, exp = Math.exp;
    const abs = Math.abs, floor = Math.floor, ceil = Math.ceil, round = Math.round;
    const min = Math.min, max = Math.max;
    const degToRad = d => d * (Math.PI / 180);
    const radToDeg = r => r * (180 / Math.PI);
    const logBase = (x, b) => Math.log(x) / Math.log(b);
    function factorial(n) {
        n = Math.trunc(Number(n));
        if (n < 0 || n > 170) throw new Error("factorial range 0..170");
        let r = 1;
        for (let i = 2; i <= n; i++) r *= i;
        return r;
    }
    function gcd(a, b) {
        a = Math.abs(Math.trunc(Number(a)));
        b = Math.abs(Math.trunc(Number(b)));
        while (b !== 0) { const t = b; b = a % b; a = t; }
        return a;
    }
    function lcm(a, b) {
        a = Math.abs(Math.trunc(Number(a)));
        b = Math.abs(Math.trunc(Number(b)));
        if (a === 0 || b === 0) return 0;
        return (a / gcd(a, b)) * b;
    }
    function nCr(n, k) {
        n = Math.trunc(n); k = Math.trunc(k);
        if (k < 0 || k > n || n > 1000) return 0;
        k = Math.min(k, n - k);
        let num = 1, den = 1;
        for (let i = 1; i <= k; i++) { num *= (n - k + i); den *= i; }
        return Math.round(num / den);
    }
    function nPr(n, k) {
        n = Math.trunc(n); k = Math.trunc(k);
        if (k < 0 || k > n || n > 1000) return 0;
        let r = 1;
        for (let i = 0; i < k; i++) r *= (n - i);
        return Math.round(r);
    }
    function isPrime(n) {
        n = Math.trunc(Number(n));
        if (n < 2) return false;
        if (n % 2 === 0) return n === 2;
        for (let d = 3; d * d <= n; d += 2) {
            if (n % d === 0) return false;
        }
        return true;
    }
    function sum(arr) { return arr.reduce((a, b) => a + Number(b), 0); }
    function mean(arr) { return arr.length ? sum(arr) / arr.length : 0; }
    function median(arr) {
        const s = [...arr].map(Number).sort((a, b) => a - b);
        if (!s.length) return 0;
        const m = Math.floor(s.length / 2);
        return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
    }
    function std(arr) {
        if (arr.length < 2) return 0;
        const mu = mean(arr);
        return Math.sqrt(sum(arr.map(x => (x - mu) * (x - mu))) / arr.length);
    }
    function dot(a, b) {
        let s = 0;
        for (let i = 0; i < Math.min(a.length, b.length); i++) s += a[i] * b[i];
        return s;
    }
    function solveQuadratic(a, b, c) {
        const disc = b * b - 4 * a * c;
        if (disc < 0) {
            const re = -b / (2 * a), im = Math.sqrt(-disc) / (2 * a);
            return [re + " + " + im + "i", re + " - " + im + "i"];
        }
        if (disc === 0) return [-b / (2 * a)];
        const s = Math.sqrt(disc);
        return [(-b + s) / (2 * a), (-b - s) / (2 * a)];
    }
    function solveLinear2(a1, b1, c1, a2, b2, c2) {
        const det = a1 * b2 - a2 * b1;
        if (Math.abs(det) < 1e-12) return "No unique solution";
        return [(c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det];
    }
    """

    public static func evaluate(_ expression: String) -> Result<String, Error> {
        let trimmed = expression.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 2048 else {
            return .failure(NSError(domain: "MathSandbox", code: 1, userInfo: [NSLocalizedDescriptionKey: "Expression empty or too long (use run_js for multi-line scripts)."]))
        }
        let blockedPatterns = [
            #"\bwhile\s*\("#,
            #"\bdo\s*\{"#,
            #"\bfor\s*\([^;]*;\s*;"#,
            #"\bfor\s*\(\s*;"#,
            #"\bFunction\s*\("#,
            #"\beval\s*\("#,
            #"\bnew\s+(?:Array|Uint8Array|Int32Array|Float64Array|ArrayBuffer)\s*\(\s*[0-9eE.+]{6,}"#,
            #"\.repeat\s*\(\s*[0-9eE.+]{6,}"#,
        ]
        for pat in blockedPatterns {
            if trimmed.range(of: pat, options: [.regularExpression, .caseInsensitive]) != nil {
                return .failure(NSError(domain: "MathSandbox", code: 2, userInfo: [NSLocalizedDescriptionKey: "Loops, dynamic eval, or huge allocations are blocked in eval_math; use run_js for scripts."]))
            }
        }

        guard let ctx = JSContext() else {
            return .failure(NSError(domain: "MathSandbox", code: 3, userInfo: [NSLocalizedDescriptionKey: "Could not initialize JSContext."]))
        }

        var capturedError: String?
        ctx.exceptionHandler = { _, err in
            capturedError = err?.toString() ?? "Evaluation error"
        }

        ctx.evaluateScript(preludeJS)
        if let err = capturedError {
            return .failure(NSError(domain: "MathSandbox", code: 4, userInfo: [NSLocalizedDescriptionKey: err]))
        }

        let value = ctx.evaluateScript(trimmed)
        if let err = capturedError {
            return .failure(NSError(domain: "MathSandbox", code: 5, userInfo: [NSLocalizedDescriptionKey: err]))
        }
        guard let val = value, !val.isUndefined else {
            return .success("ok")
        }
        if val.isObject || val.isArray {
            if let jsonData = try? JSONSerialization.data(withJSONObject: val.toObject() ?? [:], options: [.fragmentsAllowed]),
               let str = String(data: jsonData, encoding: .utf8) {
                return .success(str)
            }
        }
        return .success(val.toString() ?? "ok")
    }
}
