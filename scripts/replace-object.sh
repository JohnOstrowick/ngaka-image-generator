#!/bin/bash

set -e

IMAGE="$1"
OBJECT="$2"
PROMPT="$3"
OUT="${4:-replaced.png}"

if [ -z "$PROMPT" ]; then
	echo "Usage: $0 image object \"replacement prompt\" [output]"
	exit 1
fi

echo "Detecting $OBJECT..."

./scripts/detect-object.sh "$IMAGE" "$OBJECT" detected.jpg

echo "NOTE: SAM mask generation still requires box coordinates from DINO output."

exit 1
