#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
docker run --rm --network none --memory=2800m --cpus=2 -v "$PWD:/study" -v "$a/b-controls/refbench:/workspace/solver:ro" -e OPENBLAS_NUM_THREADS=1 "bmebench-a-$id:dev" python3 /study/"$@"
