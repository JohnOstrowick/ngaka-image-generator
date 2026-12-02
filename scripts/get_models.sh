#!/bin/bash

cd ~/Github/ngaka-image-generator/

mkdir -p models
cd models

wget -c -O sdxl-lightning-4step.safetensors \
https://huggingface.co/ByteDance/SDXL-Lightning/resolve/main/sdxl_lightning_4step.safetensors

wget -c https://huggingface.co/city96/FLUX.1-dev-gguf/resolve/main/flux1-dev-Q5_K_S.gguf

wget -c https://huggingface.co/second-state/FLUX.1-dev-GGUF/resolve/main/ae.safetensors

wget -c https://huggingface.co/second-state/FLUX.1-dev-GGUF/resolve/main/clip_l.safetensors

wget -c https://huggingface.co/second-state/FLUX.1-dev-GGUF/resolve/main/t5xxl_fp16.safetensors

wget -c https://huggingface.co/ehristoforu/stable-diffusion-v1-5-tiny/resolve/main/sd-v1-5-tiny.safetensors

wget -c https://huggingface.co/lllyasviel/fav_models/resolve/main/fav/juggernautXL_v8Rundiffusion.safetensors
