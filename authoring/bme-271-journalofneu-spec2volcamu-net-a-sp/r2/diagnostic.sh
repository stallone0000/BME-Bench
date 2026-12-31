#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
tag=bmebench-a-$id:r2
label=$1
which=$2
tests=${3:-$t/tests}
out=$a/r2-runs/$label
test -f "$tests/test.sh"
mkdir "$out"
name=sql-bme271-r2-$label-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
case "$which" in
oracle) dir=$t/solution;;
*) dir=$a/a-controls/$which;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory 4g -v "$tests":/tests:ro -v "$dir":/solution:ro -v "$out":/logs/verifier "$tag" bash -ec '
bash /solution/solve.sh
timeout -k 5 1200 bash /tests/test.sh
cat /logs/verifier/reward.txt
' > "$out/run.log" 2>&1
cat "$out/run.log"
python3 - "$out/results.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(d["counts"],d.get("elapsed_sec"),d.get("metrics",{}).get("pooled"))
for c in d["cases"]:
 if not c["passed"] and "metrics" not in c: print(c.get("name"),c["detail"][:250])
PY
