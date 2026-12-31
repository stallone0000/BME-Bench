#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
old=$(dirname "$(dirname "$a")")/easy-pool/${id}__round-1
name=sql-294-r2-replay-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
out=$a/r2/original
mkdir -p "$out"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=3g --cpuset-cpus=8,9 -v "$old/environment:/archive:ro" -v "$a/a-controls/r1_winner:/solution:ro" -v "$old/tests:/tests:ro" -v "$out:/logs/verifier" "bmebench-a-$id:r2" bash -ec '
cp /archive/*.py /archive/CONTRACT.md /workspace/
/solution/solve.sh
timeout -k 5 600 /tests/test.sh
cat /logs/verifier/reward.txt' 2>&1 | tee "$out/run.log"
