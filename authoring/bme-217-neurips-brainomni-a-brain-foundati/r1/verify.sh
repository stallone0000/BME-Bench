#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
s=$t/solution
if [[ $1 != oracle ]]; then s=$a/a-controls/$1; fi
testdir=$(realpath "${3:-$t/tests}")
name=sql-217-$2-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$s:/solution:ro" -v "$testdir:/tests:ro" "bmebench-a-$id:r1" bash -ec '
 python3 smoke.py >&2
 bash /solution/solve.sh >&2
 sha256sum spatial.py codec.py >&2
 python3 smoke.py >&2
 timeout 600 bash /tests/test.sh >&2
 cat /logs/verifier/reward.txt >&2
 cat /logs/verifier/results.json' > "$2.json" 2> "$2.log"
python3 - "$2.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(sys.argv[1],d['reward'],d.get('elapsed_sec'),d.get('summary',{}).get('pooled',d['cases'][:4]))
PY
