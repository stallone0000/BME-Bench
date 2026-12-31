#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-312-ieeetmi-patient-adaptive-echocardi
task="$(realpath ../../tasks/$id)"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name sql-echo312-$$ -v "$PWD:/private:ro" -v "$task/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec 'export PYTHONPATH=/workspace; '"$1"
