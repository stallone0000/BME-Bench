#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in "$@"; do
    ./run.sh "$name" bash -ec '/controls/install.sh r1_winner; timeout -k 3 600 python3 /controls/blas_replay.py' 2>&1 | tee "logs/r2/$name.log"
done
