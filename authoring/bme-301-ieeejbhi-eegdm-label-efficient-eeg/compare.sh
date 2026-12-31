#!/bin/bash
set -eu
cd "$(dirname "$0")"
img=bmebench-a-$(basename "$PWD"):dev
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --memory=3g --memory-swap=3g --network=none -e PYTHONPATH=/workspace \
    -v "$(realpath upstream-repo):/upstream:ro" -v "$PWD/equivalence.py:/equivalence.py:ro" "$img" python3 /equivalence.py
