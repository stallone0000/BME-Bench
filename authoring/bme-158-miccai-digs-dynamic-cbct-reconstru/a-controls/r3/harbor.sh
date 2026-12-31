#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
task=../../../../tasks/$(basename "$(realpath ../..)")
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
harbor run -p "$(realpath "$task")" -a "$1" -e docker --force-build --delete -o "$PWD/harbor" --job-name "sql-158-$2"
