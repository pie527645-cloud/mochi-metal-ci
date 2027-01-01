#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${METAL_SRC:-}" && -f "${METAL_SRC}" ]]; then
    SRC_METAL="${METAL_SRC}"
elif [[ -f "${SCRIPT_DIR}/ws_q4_gemm.metal" ]]; then
    SRC_METAL="${SCRIPT_DIR}/ws_q4_gemm.metal"
elif [[ -f "${SCRIPT_DIR}/../metal_kernels/ws_q4_gemm.metal" ]]; then
    SRC_METAL="${SCRIPT_DIR}/../metal_kernels/ws_q4_gemm.metal"
elif [[ -f "${SCRIPT_DIR}/../ws_q4_gemm.metal" ]]; then
    SRC_METAL="${SCRIPT_DIR}/../ws_q4_gemm.metal"
else
    echo "ERROR: ws_q4_gemm.metal not found (set METAL_SRC or place alongside script)." >&2
    exit 1
fi

BUILD_DIR="${SCRIPT_DIR}/build_cloud_mac"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

echo "=== Environment ==="
uname -a
sw_vers
xcodebuild -version
xcrun -sdk macosx metal --version
xcrun -sdk iphoneos metal --version
echo "metal_src=${SRC_METAL}"

echo ""
echo "=== Compile ws_q4_gemm.metal (iphoneos, -Wall -Werror) ==="
xcrun -sdk iphoneos metal -std=metal3.0 -c -O2 -Wall -Werror "${SRC_METAL}" -o "${BUILD_DIR}/ws_q4_gemm_ios.air"
xcrun -sdk iphoneos metallib "${BUILD_DIR}/ws_q4_gemm_ios.air" -o "${BUILD_DIR}/ws_q4_gemm_ios.metallib"
ls -lh "${BUILD_DIR}/ws_q4_gemm_ios.metallib"

echo ""
echo "=== Compile ws_q4_gemm.metal (macosx, -Wall -Werror) ==="
xcrun -sdk macosx metal -std=metal3.0 -c -O2 -Wall -Werror "${SRC_METAL}" -o "${BUILD_DIR}/default.air"
xcrun -sdk macosx metallib "${BUILD_DIR}/default.air" -o "${BUILD_DIR}/default.metallib"
ls -lh "${BUILD_DIR}/default.metallib"

echo ""
echo "=== Compile test_ws_q4_metal.mm ==="
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -framework Metal -framework Foundation \
    "${SCRIPT_DIR}/test_ws_q4_metal.mm" \
    -o "${BUILD_DIR}/test_ws_q4_metal"
ls -lh "${BUILD_DIR}/test_ws_q4_metal"

echo ""
echo "=== Execute test_ws_q4_metal ==="
"${BUILD_DIR}/test_ws_q4_metal" "${BUILD_DIR}/default.metallib"
