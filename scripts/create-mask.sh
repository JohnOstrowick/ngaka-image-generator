#!/bin/bash

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

IMAGE="$1"
X="$2"
Y="$3"
W="$4"
H="$5"
OUT="${6:-mask.png}"

if [ -z "$H" ]; then
	echo "Usage: $0 image x y width height [output]"
	exit 1
fi

cd "$ROOT/sam/build"

./sam_cpp_test \
	-encoder="$ROOT/models/sam/sam2.1_tiny/sam2.1_tiny_preprocess.onnx" \
	-decoder="$ROOT/models/sam/sam2.1_tiny/sam2.1_tiny.onnx" \
	-image="$IMAGE" \
	"$X" "$Y" "$W" "$H"

mv mask_box1.png "$OUT"
