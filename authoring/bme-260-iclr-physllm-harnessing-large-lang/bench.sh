#!/bin/bash
set -eu
id=bme-260-iclr-physllm-harnessing-large-lang
a=$PWD/authoring/$id
t=$PWD/tasks/$id
name=$1
shift
code=$a/a-controls/$name
if [ "$name" = oracle ]; then code=$t/solution; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$code:/solution:ro" -v "$t/tests:/tests:ro" bmebench-a-$id:dev bash -ec '
/solution/solve.sh
if [ "$#" -eq 0 ]; then
 /tests/test.sh
 cat /logs/verifier/reward.txt
else
 python3 -B /tests/grade.py "$@" || test "$?" = 1
fi
cat /sys/fs/cgroup/memory.peak
' -- "$@"
