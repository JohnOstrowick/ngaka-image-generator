#!/bin/bash

set -e

IMAGE="$1"

if [ -z "$IMAGE" ]; then
	echo "Usage: $0 image"
	exit 1
fi

ollama run moondream "Describe this image in detail: $IMAGE"
