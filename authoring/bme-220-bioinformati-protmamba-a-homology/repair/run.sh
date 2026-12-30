#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=${PWD##*/}
t="$(realpath "../../tasks/$task")"
script="$t/solution/solve.sh"
if [[ $1 != oracle ]]; then script="$PWD/a-controls/$1.sh"; fi
out="$PWD/repair/$2"
mkdir -p "$out"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "sql-220-$2" -v "${3:-$t/tests}:/tests:ro" -v "$script:/run.sh:ro" -v "$out:/logs/verifier" "bmebench-a-$task:dev" bash -ec '
bash /run.sh
time bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak.bytes'
python3 - "$out" <<'PY'
import json, sys
r=json.load(open(sys.argv[1]+'/results.json'))
print(sys.argv[1],r['suite'])
for c in r['cases']:
 if c['name'].startswith('F'):
    print(c['name'][:3],*[round(x,6) for x in c.get('metrics',{}).values() if isinstance(x,(int,float))])
PY
