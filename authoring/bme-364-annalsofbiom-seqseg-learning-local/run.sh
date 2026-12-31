#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
mode=$1
shift
docker run --rm --name "sql-364-$mode-$$" --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec '
mode=$1
shift
if [[ $mode = oracle ]]; then /solution/solve.sh; else bash /controls/"$mode".sh; fi
if [[ $# = 0 ]]; then bash /tests/test.sh; cat /logs/verifier/reward.txt; else python3 /tests/verify.py "$@"; fi
' bash "$mode" "$@"
