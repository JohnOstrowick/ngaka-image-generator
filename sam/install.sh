#!/bin/bash

set -e

BASE="$HOME/Github"
DIR="$BASE/sam-cpp"
ORT="onnxruntime-linux-x64-gpu-1.23.2"

sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    unzip \
    libopencv-dev \
    libgflags-dev

mkdir -p "$BASE"
cd "$BASE"

if [ ! -d "$DIR/.git" ]; then
    git clone https://github.com/ryouchinsa/sam-cpp-macos.git sam-cpp
fi

cd "$DIR"

if [ ! -d sam2.1_tiny ]; then
    wget -O sam2.1_tiny.zip \
        https://huggingface.co/rectlabel/segment-anything-onnx-models/resolve/main/sam2.1_tiny.zip

    unzip sam2.1_tiny.zip
fi

if [ ! -d "$ORT" ]; then
    wget -O onnxruntime-gpu.tgz \
        https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-x64-gpu-1.23.2.tgz

    tar -xzf onnxruntime-gpu.tgz
fi

/usr/bin/cmake -S . -B build \
    -DONNXRUNTIME_ROOT_DIR="$DIR/$ORT"

/usr/bin/cmake --build build -j"$(nproc)"

export LD_LIBRARY_PATH="$DIR/$ORT/lib:$LD_LIBRARY_PATH"

./build/sam_cpp_test \
    -encoder="sam2.1_tiny/sam2.1_tiny_preprocess.onnx" \
    -decoder="sam2.1_tiny/sam2.1_tiny.onnx" \
    -image="david-tomaseti-Vw2HZQ1FGjU-unsplash.jpg" \
    -device="cuda:0"

sudo apt-get install libcudnn9-cuda-12
