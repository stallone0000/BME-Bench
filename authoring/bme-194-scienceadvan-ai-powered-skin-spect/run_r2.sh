#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r2
method=$1
name=$2
seed=${3:-dev}
log=$a/logs/r2/$name
mkdir -p "$log"
tests=$t/tests
impl="$a/a-controls/$method"
if [ "$method" = oracle ]; then impl="$t/solution"; fi
if [ "$seed" = original ]; then
  tests=$a/../../easy-pool/${id}__round-1/tests
elif [ "$seed" != dev ]; then
  tests=$(mktemp -d)
  cp -r "$t/tests/." "$tests/"
  sed -i "s/^BASE_SEED = .*/BASE_SEED = $seed/" "$tests/grade.py"
fi
container="sql-bme194-r2-$name-$$"
cleanup(){
  docker rm -f "$container" >/dev/null 2>&1 || true
  if [[ "$tests" == /tmp/tmp.* ]]; then rm -rf "$tests"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
date +%s > "$log/start"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$container" --network none --memory=4g -v "$impl:/solution:ro" -v "$tests:/tests:ro" -v "$log:/logs/verifier" "$tag" bash -ec 'bash /solution/solve.sh; if [ -f /solution/probe.sh ]; then bash /solution/probe.sh; else bash /tests/test.sh; cat /logs/verifier/reward.txt; fi' 2>&1 | tee "$log/output"
date +%s > "$log/end"
