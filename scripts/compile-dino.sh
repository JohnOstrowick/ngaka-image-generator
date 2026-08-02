#!/bin/bash

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$ROOT/grounding-dino/cpp"

g++ -std=c++17 \
main.cpp \
-I"$ROOT/thirdparty/onnxruntime/include" \
-L"$ROOT/thirdparty/onnxruntime/lib" \
-lonnxruntime \
$(pkg-config --cflags --libs opencv4) \
-o grounding-dino

echo
echo "Build complete."
