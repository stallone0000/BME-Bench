#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-335-ieeetmi-deepsparse-a-foundation-mo
a=$PWD
t=$(realpath "../../tasks/$id")
tag=bmebench-a-$id:dev
if [[ $1 = build ]]; then
  docker build --network none -t "$tag" "$t/environment"
  exit
fi
name="sql-335-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --name "$name" --memory 3g --memory-swap 3g -v "$a:/private:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "$tag" bash -ec "$1"
