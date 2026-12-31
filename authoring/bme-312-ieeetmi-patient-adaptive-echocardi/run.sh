#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-312-ieeetmi-patient-adaptive-echocardi
task="$(realpath ../../tasks/$id)"
name=sql-echo312-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$PWD:/private:ro" -v "$task/solution:/solution:ro" -v "$PWD/../../easy-pool/${id}__round-0/tests:/tests:ro" -v "$PWD/../../easy-pool/${id}__round-0/environment:/archive:ro" "bmebench-a-$id:r1" timeout -k 5 590 bash -ec 'export PYTHONPATH=/workspace; '"$1"
