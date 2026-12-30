#!/bin/bash
set -euo pipefail
base=$(dirname "$(realpath "$0")")
a=$(dirname "$base")
id=${a##*/}
old=$a/../../easy-pool/${id}__round-0
name=sql-a210-r0-replay-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory 4g -v "$a/a-controls/r0_winner:/winner:ro" -v "$old:/old:ro" "bmebench-a-$id:r1" bash -ec '
    cp -r /old/environment/. /workspace/
    cp -r /old/tests /tests
    cp /winner/*.cpp src/
    /tests/test.sh >&2
    cat /logs/verifier/results.json
    ' > "$base/replay.json" 2>"$base/replay.log"
cat "$base/replay.log"
