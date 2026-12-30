#!/bin/bash
set -eu
cd /data/shared/benchmarks/bme-bench
id=bme-236-bioinformati-molpif-a-parameter-in
a=$PWD/authoring/$id
t=$PWD/tasks/$id
name=sql-$id-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --name "$name" --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$a:/private" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec "$1"
