#!/bin/bash
set -eu
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$t/tests:/bench:ro" -v "$t/solution:/solution:ro" -v "$a:/study:ro" -e PYTHONPATH=/workspace:/bench -e PYTHONDONTWRITEBYTECODE=1 bmebench-a-$id:dev bash -c "/solution/solve.sh; ${3:-:}; python3 /study/inspect_motion.py $1 $2"
