#!/bin/bash
set -eu
a=$(realpath "$(dirname "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
mode=$1
suite=${2:-dev}
tests=$t/tests
if [[ $suite == stress ]]; then tests="$a/stress"; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "sql-304-$mode" -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec '
case "$1" in
    oracle) /solution/solve.sh ;;
    standalone_bypass|nop) bash /controls/$1.sh ;;
    *) cp /controls/$1.py /workspace/predict_save.py ;;
esac
bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
echo peak $(cat /sys/fs/cgroup/memory.peak)
' _ "$mode"
