#!/bin/bash
cd "$(dirname "$0")"
docker run --rm --network none --gpus all --memory=3g --cpus=2 -v "$PWD:/private" -v "$PWD/../../tasks/$(basename "$PWD")/environment:/workspace:ro" -w /private -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -e OMP_NUM_THREADS=1 bmebench-base-neuro-signal:arm64 python3 train.py
