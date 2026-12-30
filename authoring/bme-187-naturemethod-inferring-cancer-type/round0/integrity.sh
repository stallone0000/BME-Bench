#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$PWD
T=$(realpath "../../tasks/$(basename "$A")")
image=bmebench-a-$(basename "$A"):dev
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g \
    -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" -v "$A:/private:ro" -e PYTHONPATH=/tests:/workspace "$image" bash -ec '
    bash /solution/solve.sh
    python3 smoke.py
    g++ -O3 /tests/truth.cpp -o /tmp/truth
    python3 /private/brute.py
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1
    python3 /private/audit.py' | tee results/integrity.log
