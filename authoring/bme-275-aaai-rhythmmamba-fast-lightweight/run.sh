#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
img=bmebench-a-$id:dev
which=$1
suite=$2
log=$3
mount=$a/a-controls/$which
hook=/control/apply.sh
if [ "$which" = oracle ]; then
    mount=$t/solution
    hook=/solution/solve.sh
fi
tests=$t/tests
if [ "$suite" = fresh ]; then tests=$a/fresh; fi
name=sql-bme275-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --memory=3g --memory-swap=3g --network=none \
    -v "$mount:$(dirname "$hook"):ro" -v "$tests:/tests:ro" "$img" \
    sh -ec "$hook; if [ '$which' = oracle ]; then python3 smoke.py; fi; /tests/test.sh; echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)" > "$a/logs/$log" 2>&1
cat "$a/logs/$log"
