#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")"/.. && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
variant=$1
tests=${2:-$t/tests}
out=$a/repair/outputs/$3
mkdir -p "$out"
vol=$a/a-controls/$variant
if [ "$variant" = oracle ]; then vol=$t/solution; fi
extra=()
if [[ "$tests" == "$a/repair/original" ]]; then extra=(-v "$a/repair/old-contract.md:/workspace/CONTRACT.md:ro"); fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none \
 "${extra[@]}" -v "$tests:/tests:ro" -v "$vol:/solution:ro" -v "$out:/logs/verifier" "bmebench-a-$id:dev" bash -ec '
    bash /solution/solve.sh
    python3 smoke.py
    start=$SECONDS
    bash /tests/test.sh
    echo seconds $((SECONDS-start))
    echo peak $(cat /sys/fs/cgroup/memory.peak)
    cat /logs/verifier/reward.txt' >"$out/console.log" 2>&1
tail -3 "$out/console.log"
