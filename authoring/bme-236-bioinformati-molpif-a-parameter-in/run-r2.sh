#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
i=$(basename "$a")
t=$(realpath "$a/../../tasks/$i")
tag=bmebench-a-$i:r2
cd "$t"
if [[ $1 == build ]]; then docker build -t "$tag" environment; exit; fi
name=sql-236-r2-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' TERM INT HUP
run=$1; shift
dir="$a/logs/r2/$run"
mkdir -p "$dir"
extra=()
if [[ $run == extract || $run == audit* ]]; then extra=(-v "$a:/private" -v "$a/upstream-repo/example:/samples:ro"); fi
docker run --name "$name" --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=4g --network=none -v "$dir:/logs/verifier" -v "${TEST_DIR:-$t/tests}:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "${extra[@]}" "$tag" bash -ec "$*"
