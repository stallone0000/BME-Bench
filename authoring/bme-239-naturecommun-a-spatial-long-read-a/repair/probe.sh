#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t="$a/../../tasks/$id"
s="$a/a-controls/$1"
if [[ $1 == oracle ]]; then s="$t/solution"; fi
tests=${3:-"$t/tests"}
out="$PWD/$2"
mkdir -p "$out"
container=sql-239-repair-$$
trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$container" --network none -v "$PWD/probe.py:/probe.py:ro" --memory=3g -v "$s:/solution:ro" -v "$tests:/tests:ro" -v "$out:/logs/verifier" bmebench-a-$id:dev bash -ec 'python3 smoke.py; bash /solution/solve.sh; python3 smoke.py; python3 /probe.py' | tee "$out/log"
