#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
img=bmebench-a-$id:dev
export variant=$1 seed=$2
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --memory=3g --memory-swap=3g --network=none -e PYTHONPATH=/workspace -e variant -e seed \
    -v "$PWD:/check:ro" -v "$task/solution:/solution:ro" "$img" bash -ec '
    cp -r /workspace /frozen
    if [ "$variant" = oracle ]; then
        /solution/solve.sh
        python3 smoke.py
    else
        bash "/check/a-controls/$variant.sh"
    fi
    PYTHONPATH=/frozen python3 -u /check/evaluate.py "$seed"
    cat /sys/fs/cgroup/memory.peak'
