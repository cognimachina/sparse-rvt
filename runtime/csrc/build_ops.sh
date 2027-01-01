#!/bin/bash
# Build rvt_ops.cpp into build/<machine>/librvt_ops.so, the ONNX Runtime custom-operator library (domain "rvt").
# Usage: build_ops.sh ORT_INCLUDE_DIR
#   ORT_INCLUDE_DIR = the include folder of the ONNX Runtime release of the same version as the Python wheel
#   (1.32.0), for example onnxruntime-linux-x64-1.32.0/include of the release archive (the same header on the Pi).
# No link against libonnxruntime (the API table comes from RegisterCustomOps). OpenMP is linked for the "omp"
# backend only; the default backend uses the runtime's own thread pool.
# x86_64: AVX2 + FMA (PC, for the correctness gate); aarch64: -mcpu=cortex-a76 (Raspberry Pi 5).
set -eu
INC=${1:?include dir of ONNX Runtime 1.32.0}
D=$(cd "$(dirname "$0")" && pwd)
M=$(uname -m)
OUT=$D/build/$M
mkdir -p "$OUT"
if [ "$M" = x86_64 ]; then ARCH="-mavx2 -mfma"; else ARCH="-mcpu=cortex-a76"; fi
set -x
g++ -O3 -std=gnu++17 -fPIC -fopenmp -ffp-contract=fast -fvisibility=hidden $ARCH -Wall -I"$INC" \
    -c "$D/rvt_ops.cpp" -o "$OUT/rvt_ops.o"
g++ -shared -fopenmp -o "$OUT/librvt_ops.so" "$OUT/rvt_ops.o"
set +x
echo "built $OUT/librvt_ops.so (g++ $(g++ -dumpfullversion))"
sha256sum "$OUT/librvt_ops.so"
