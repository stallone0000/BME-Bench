#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
./docker.sh 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace:/tests; /solution/solve.sh; python3 /devwork/'"$1.py" | tee "dev/$1.log"
