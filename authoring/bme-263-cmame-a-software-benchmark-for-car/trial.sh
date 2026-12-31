#!/bin/bash
set -eu
id=bme-263-cmame-a-software-benchmark-for-car
a=$PWD/authoring/$id
t=$PWD/tasks/$id
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$a:/devwork:ro" bmebench-a-$id:dev bash -ec "$1"
