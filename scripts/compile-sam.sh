#!/bin/bash

#wget -c https://huggingface.co/rectlabel/segment-anything-onnx-models/resolve/main/sam2.1_tiny.zip

sudo apt install libopencv-dev
sudo apt install libgflags-dev
ln -s libonnxruntime.so.1.23.2 thirdparty/onnxruntime/lib/libonnxruntime.so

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
