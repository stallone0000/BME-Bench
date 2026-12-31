#!/bin/bash
set -eu
a=$(realpath "$(dirname "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
dev=bmebench-a-$id:dev
mode=$1
log=$a/$2.log
shift 2
start=$(date +%s.%N)
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network=none --name sql-270-"$$" \
-v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$a/independent.py:/independent.py:ro" "$dev" bash -ec '
if [ "$1" = oracle ]; then /solution/solve.sh; else /controls/"$1".sh; fi
if [ -n "${2:-}" ]; then python3 -IB /independent.py "$2"; else /tests/test.sh; cat /logs/verifier/reward.txt; fi
cat /sys/fs/cgroup/memory.peak' -- "$mode" "$@" > "$log" 2>&1
echo "$start $(date +%s.%N)" > "$log.time"
