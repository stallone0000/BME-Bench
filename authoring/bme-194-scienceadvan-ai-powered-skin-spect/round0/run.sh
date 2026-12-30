#!/bin/bash
set -eu
set -o pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:dev
method=$1
name=$2
seed=${3:-374256}
mkdir -p "$a/logs/$name"
tests=$t/tests
if [ "$seed" != 374256 ]; then
  tests=$a/logs/$name/stress
  mkdir -p "$tests"
  cp "$t/tests/"* "$tests/"
  sed -i "s/^SEED = .*/SEED = $seed/" "$tests/verify.py"
fi
impl="$a/a-controls/$method"
if [ "$method" = oracle ]; then impl="$t/solution"; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$impl:/solution:ro" -v "$tests:/tests:ro" -v "$a/logs/$name:/logs/verifier" "$tag" bash -ec 'bash /solution/solve.sh; bash /tests/test.sh; cat /logs/verifier/reward.txt' 2>&1 | tee "$a/logs/$name/output"
