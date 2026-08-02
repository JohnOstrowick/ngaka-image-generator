#!/bin/bash

set -e

IMAGE="$1"
BACKGROUND="$2"
OUT="${3:-background-change.png}"

if [ -z "$BACKGROUND" ]; then
	echo "Usage: $0 image \"new background\" [output]"
	exit 1
fi

echo "Background replacement needs person segmentation mask."
echo "Waiting for DINO/SAM integration."

exit 1
