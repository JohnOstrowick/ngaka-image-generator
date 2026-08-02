#!/bin/bash

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

rm -rf "$ROOT/sam/build"
mkdir -p "$ROOT/sam/build"

cd "$ROOT/sam/build"

/usr/bin/cmake \
-DONNXRUNTIME_INCLUDE_DIR="$ROOT/thirdparty/onnxruntime/include" \
-DONNXRUNTIME_LIBRARY="$ROOT/thirdparty/onnxruntime/lib/libonnxruntime.so" \
..

make -j"$(nproc)"

echo
echo "Build complete."
