#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
mkdir -p results
run_case(){
    local kind=$1 suite=$2 name=$3 tests=$t/tests
    if [[ $suite = unseen ]]; then tests=$PWD/stress; fi
    local start=$SECONDS
    docker run --rm --name "sql-a-$id-$name" --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none --gpus all -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec '
    if [[ $1 == oracle ]]; then /solution/solve.sh
    else bash /controls/"$1".sh; fi
    /tests/test.sh
    echo reward $(cat /logs/verifier/reward.txt)
    cat /sys/fs/cgroup/memory.peak' -- "$kind" 2>&1 | tee "results/$name.log"
    echo "docker elapsed $((SECONDS-start))" | tee -a "results/$name.log"
}
run_case "$@"
