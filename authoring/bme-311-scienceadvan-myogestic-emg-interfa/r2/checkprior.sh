#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
t=$(dirname "$(dirname "$(dirname "$PWD")")")/tasks/$id
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name sql-bme311-checkprior --memory=3g --memory-swap=3g --network none -v "$PWD/trial-prior:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD/checkprior.py:/checkprior.py:ro" "bmebench-a-$id:dev" bash -ec 'bash /solution/solve.sh; python3 /checkprior.py'
