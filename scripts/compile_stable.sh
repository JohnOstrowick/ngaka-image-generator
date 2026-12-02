cd ~/Github/ngaka-image-generator/stable-diffusion.cpp
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DSD_CUDA=ON \
    -DSD_VULKAN=ON \
    -DSD_WEBM=OFF \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
    -DCUDAToolkit_ROOT=/usr/local/cuda-13.1 \
    -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build --config Release -j$(nproc)
