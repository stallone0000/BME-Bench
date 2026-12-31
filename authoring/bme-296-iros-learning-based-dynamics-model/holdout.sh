#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$a/../../tasks/$id
control=${1:-oracle}
p="$a/a-controls/$control"
if [[ $control == oracle ]]; then p=$t/solution; fi
other=()
if [[ ${2:-} == holdout ]]; then other=(-v "$a/holdout.py:/tests/verify.py:ro"); fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network=none \
 --name "sql-296-$control-$$" -v "$p:/solution:ro" -v "$t/tests:/tests:ro" "${other[@]}" bmebench-a-$id:dev \
 bash -c 'bash /solution/solve.sh && bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak'
