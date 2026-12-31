#!/bin/bash
set -eu
cd "$(dirname "$0")"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --gpus all -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -v "$PWD":/train:ro -v "$PWD/../../tasks/${PWD##*/}/environment":/workspace -w /workspace bmebench-base-imaging-gpu:arm64 python3 -u /train/train.py
