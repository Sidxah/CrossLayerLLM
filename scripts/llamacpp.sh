#!/bin/bash
# Stage 4 - the same model in another runtime: llama.cpp.
# Run on the GPU machine, from the root of the repository:
#     bash scripts/llamacpp.sh
#
# The V100 needs a CUDA 12 compiler (CUDA 13 dropped the card). If the system
# compiler is newer, install one without root, for example with micromamba:
#     micromamba create -p ~/tools/cuda12 -c nvidia/label/cuda-12.4.1 \
#         cuda-nvcc cuda-cudart-dev cuda-cudart-static cuda-driver-dev libcublas-dev cuda-cccl cuda-nvml-dev
set -eo pipefail                          # a tool that fails stops the script, even in front of "| tee"
trap 'kill $sampler 2>/dev/null' EXIT     # and the memory sampler never outlives it

CUDA=${CUDA:-$HOME/tools/cuda12}            # CUDA 12 toolkit
LLAMA=${LLAMA:-$HOME/tools/llama.cpp}       # where llama.cpp is cloned and built
MODELS=${MODELS:-/tmp/crosslayer-models}    # where the GGUF files are stored
OUT=results/llamacpp
mkdir -p "$OUT" "$MODELS"

export LD_LIBRARY_PATH=$CUDA/lib:$LLAMA/build/bin:$LD_LIBRARY_PATH   # needed to link and to run

# 1. Build for the V100 (architecture sm_70).
COMMIT=918fe468dbaae80bcdaf975c1b368023f2578ead    # the commit that was measured
if [ ! -d "$LLAMA" ]; then
    git init -q "$LLAMA"
    git -C "$LLAMA" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $COMMIT
    git -C "$LLAMA" checkout -q FETCH_HEAD
fi
git -C "$LLAMA" log -1 --format="llama.cpp commit %H (%cd)" | tee "$OUT/version.txt"
if [ ! -x "$LLAMA/build/bin/llama-bench" ]; then
    PATH=$CUDA/bin:$PATH cmake -S "$LLAMA" -B "$LLAMA/build" -G Ninja \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release \
        -DCUDAToolkit_ROOT="$CUDA" -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" -DLLAMA_CURL=OFF
    PATH=$CUDA/bin:$PATH cmake --build "$LLAMA/build" -j 14 --target llama-bench llama-batched-bench
fi

# 2. The same model in three precisions, as GGUF files.
for q in f16 Q8_0 Q4_K_M; do
    [ -f "$MODELS/Qwen2.5-1.5B-Instruct-$q.gguf" ] || \
        hf download bartowski/Qwen2.5-1.5B-Instruct-GGUF "Qwen2.5-1.5B-Instruct-$q.gguf" --local-dir "$MODELS"
done

# 3. Measure. -ngl 99 puts every layer on the GPU.
for q in f16 Q8_0 Q4_K_M; do
    model=$MODELS/Qwen2.5-1.5B-Instruct-$q.gguf
    # Sample the memory used on the card five times a second while this model runs.
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$OUT/memory_$q.txt" &
    sampler=$!
    # One sequence: prefill speed for each context length (-p), decode speed (-n).
    "$LLAMA/build/bin/llama-bench" -m "$model" -ngl 99 -p 128,512,1024,2048,4096 -n 64 -r 5 -o md \
        | tee "$OUT/bench_$q.md"
    # Several sequences at once (-npl), each with a prompt of -npp tokens.
    "$LLAMA/build/bin/llama-batched-bench" -m "$model" -ngl 99 -c 34000 -b 2048 -ub 512 \
        -npp 128,1024 -ntg 32 -npl 1,8,32 2>&1 | grep -E "^\|" | tee "$OUT/batched_$q.md"
    kill $sampler
    peak=$(sort -n "$OUT/memory_$q.txt" | tail -1)
    echo "peak memory used on the card: $peak MiB" | tee "$OUT/memory_$q.txt"
done
