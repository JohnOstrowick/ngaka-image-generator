#!/bin/bash

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/grounding-dino/cpp"

#bash ../../scripts/compile-dino.sh

LD_LIBRARY_PATH="$ROOT/thirdparty/onnxruntime/lib:$LD_LIBRARY_PATH" \
./grounding-dino \
"$ROOT/models/grounding-dino/model.onnx" \
"$1" \
"$2" \
"$3" \
false
