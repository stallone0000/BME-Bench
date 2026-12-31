#!/bin/bash
set -eu
A=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$A")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --memory-swap=3g -v "$A/upstream-repo:/source:ro" -v "$A/audit.py:/audit.py:ro" -e PYTHONPATH=/workspace "bmebench-a-$id:dev" python3 /audit.py
