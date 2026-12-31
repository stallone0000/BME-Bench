#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=$(basename "$a")
t=$(realpath "../../tasks/$id")
case "$1" in
oracle) script=/solution/solve.sh ;;
*) script=/controls/$1 ;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none --name "sql-358-$1-$3" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:dev" bash -c "set -e; $script; /tests/test.sh $2; cat /logs/verifier/reward.txt" >"runs/$3.log" 2>&1
tail -3 "runs/$3.log"
