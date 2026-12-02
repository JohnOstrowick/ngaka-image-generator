#!/bin/bash

ROOT="$PWD"
cd sam/build

./sam_cpp_test \
    -encoder="$ROOT/models/sam/sam2.1_tiny/sam2.1_tiny_preprocess.onnx" \
    -decoder="$ROOT/models/sam/sam2.1_tiny/sam2.1_tiny.onnx" \
    -image="$ROOT/jag.jpg" \
    "$ROOT/jag.json"
