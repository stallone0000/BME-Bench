#!/bin/bash
set -euo pipefail
c=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$(dirname "$c")")
root=$(cd "$c"/../../.. && pwd)
t=$root/tasks/$id
tag=bmebench-a-$id:r2
control=$1
label=${2:-$control}
tests=$t/tests
dir=$c/logs/round2/$label
mkdir -p "$dir"
cmd='bash /control/install.sh'
case "$control" in
 oracle) cmd='bash /solution/solve.sh';;
 archived) control=r1_winner; tests=$root/easy-pool/${id}__round-1/tests
 cmd='bash /control/install.sh; cp --parents src/{main.cpp,Search.cpp,Search.hpp,Makefile} clt_infer/{monitor,read_model,reconstruct,cli}.py /logs/verifier/';;
esac
if [[ $label == fresh* ]]; then tests=$c/validation2; fi
if [[ $label == regression ]]; then tests=$c/calibration/r2a/validation2; fi
name="a153-r2-$label-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
if [[ $control == pilot2 || $control == diagnostic ]]; then cmd="bash /control/install.sh; exit"; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=4g --name "$name" -e PYTHONDONTWRITEBYTECODE=1 \
 -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$c/$control:/control:ro" -v "$dir:/logs/verifier" \
 "$tag" bash -ec "$cmd; bash /tests/test.sh" >"$dir/run.log" 2>&1
tail -14 "$dir/run.log"
