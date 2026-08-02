#!/bin/bash

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

IMAGE="$1"
MASK="$2"
PROMPT="$3"
OUT="${4:-inpaint.png}"

if [ -z "$PROMPT" ]; then
	echo "Usage: $0 image mask \"prompt\" [output]"
	exit 1
fi

"$ROOT/stable-diffusion.cpp/build-cuda/bin/sd-cli" \
	--mode img_gen \
	--init-img "$IMAGE" \
	--mask "$MASK" \
	-m "$ROOT/models/sd-v1-5-tiny.safetensors" \
	-p "$PROMPT" \
	-o "$OUT"
