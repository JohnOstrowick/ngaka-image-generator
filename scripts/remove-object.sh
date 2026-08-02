#!/bin/bash

set -e

IMAGE="$1"
OBJECT="$2"
OUT="${3:-removed.png}"

if [ -z "$OBJECT" ]; then
	echo "Usage: $0 image object [output]"
	exit 1
fi

./scripts/replace-object.sh \
	"$IMAGE" \
	"$OBJECT" \
	"remove the object and naturally reconstruct the background" \
	"$OUT"
