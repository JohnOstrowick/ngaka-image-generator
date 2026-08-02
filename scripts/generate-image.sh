#!/bin/bash

cd /home/john/Github/stable-diffusion.cpp || exit 1

PROMPT="a red apple on a wooden table"
OUTFILE="output.png"
WIDTH="512"
HEIGHT="512"
STEPS="25"
SEED="-1"
CFG_SCALE="6"
SAMPLER="euler_a"
NEGATIVE_PROMPT=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        -p|--prompt) PROMPT="$2"; shift 2 ;;
        -o|--output) OUTFILE="$2"; shift 2 ;;
        -W|--width) WIDTH="$2"; shift 2 ;;
        -H|--height) HEIGHT="$2"; shift 2 ;;
        -s|--steps) STEPS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --cfg-scale) CFG_SCALE="$2"; shift 2 ;;
        --sampling-method) SAMPLER="$2"; shift 2 ;;
        -n|--negative-prompt) NEGATIVE_PROMPT="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

COMMAND=(
    ./build-cuda/bin/sd-cli
    -m models/sd-v1-5-tiny.safetensors
    -p "$PROMPT"
    -W "$WIDTH"
    -H "$HEIGHT"
    --steps "$STEPS"
    --seed "$SEED"
    --cfg-scale "$CFG_SCALE"
    --sampling-method "$SAMPLER"
    -o "$OUTFILE"
)

if [ -n "$NEGATIVE_PROMPT" ]; then
    COMMAND+=( -n "$NEGATIVE_PROMPT" )
fi

"${COMMAND[@]}"

echo
echo "Output   : $OUTFILE"
echo "Size     : ${WIDTH}x${HEIGHT}"
echo "Steps    : $STEPS"
echo "Seed     : $SEED"
echo "CFG scale: $CFG_SCALE"
echo "Sampler  : $SAMPLER"
