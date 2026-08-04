#!/bin/bash

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DINO="$ROOT/grounding-dino/cpp"
MODEL="$ROOT/models/grounding-dino/model.onnx"
ONNX_LIB="$ROOT/thirdparty/onnxruntime/lib"

SOURCE_IMAGE="$(realpath "$1")"
TARGET="$2"
OUTFILE="$(realpath -m "${3:-detected.jpg}")"

if [ ! -f "$SOURCE_IMAGE" ]; then
	echo "Source image not found: $SOURCE_IMAGE"
	exit 1
fi

if [ -z "$TARGET" ]; then
	echo "Usage: $0 source.jpg \"object\" [output.jpg]"
	exit 1
fi

export LD_LIBRARY_PATH="$ONNX_LIB:$LD_LIBRARY_PATH"

cd "$DINO"

echo "$MODEL | $SOURCE_IMAGE | $TARGET"
./grounding-dino \
	"$MODEL" \
	"$SOURCE_IMAGE" \
	"$TARGET" \
	"$OUTFILE"
