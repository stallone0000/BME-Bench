#!/bin/bash
set -eu
cd "$(dirname "$0")"/../..
id=bme-290-iclr-benchmarking-ecg-fms-a-realit
image=bmebench-a-$id:dev
a="$PWD/authoring/$id"
t="$PWD/tasks/$id"
if [ "$1" = build ]; then
    docker build --network none -t "$image" "$t/environment"
    exit
fi
scenario=$1
suite=${2:-dev}
extra=()
if [ "$suite" = fresh ]; then extra+=(-v "$a/fresh.py:/tests/grade.py:ro"); fi
if [ "$scenario" = oracle ]; then
    extra+=(-v "$t/solution:/solution:ro")
    action='bash /solution/solve.sh'
else
    extra+=(-v "$a/a-controls/$scenario:/control:ro")
    action='bash /control/run.sh'
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=2800m --memory-swap=2800m --name "sql-290-$scenario-$suite-$$" -v "$t/tests:/tests:ro" "${extra[@]}" "$image" bash -ec "$action; bash /tests/test.sh; echo reward=\$(cat /logs/verifier/reward.txt); cat /sys/fs/cgroup/memory.peak"
