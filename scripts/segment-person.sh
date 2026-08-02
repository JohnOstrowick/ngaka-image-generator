#!/bin/bash

set -e

IMAGE="$1"
OUT="${2:-person-mask.png}"

if [ -z "$IMAGE" ]; then
	echo "Usage: $0 image [output]"
	exit 1
fi

echo "Person segmentation requires DINO JSON + SAM mask pipeline."

exit 1
