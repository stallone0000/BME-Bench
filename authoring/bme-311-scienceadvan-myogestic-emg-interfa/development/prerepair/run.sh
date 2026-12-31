#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
variant=$1
which=$2
vol=$a/a-controls/$variant
if [ "$variant" = oracle ]; then vol=$t/solution; fi
tests=$t/tests
if [ "$which" != dev ]; then tests=$a/$which; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none \
 -v "$tests:/tests:ro" -v "$vol:/solution:ro" "bmebench-a-$id:dev" bash -ec '
    if test -f /solution/solve.sh; then bash /solution/solve.sh; fi
    start=$SECONDS
    bash /tests/test.sh
    echo seconds $((SECONDS-start))
    echo peak $(cat /sys/fs/cgroup/memory.peak)
    cat /logs/verifier/reward.txt'
