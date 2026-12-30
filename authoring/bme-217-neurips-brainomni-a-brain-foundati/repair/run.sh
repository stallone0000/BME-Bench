#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
name=$1
s=$t/solution
if [[ ${2:-oracle} != oracle ]]; then s=$a/a-controls/$2; fi
tests=$t/tests
if [[ -n ${3:-} ]]; then
    tests=$(mktemp -d)
    chmod 755 "$tests"
    trap 'rm -rf "$tests"' EXIT
    cp "$t"/tests/* "$tests"/
    sed -i "s/217000/$3/;s/219000 + ei/$(($3+2000)) + ei/" "$tests/grade.py"
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-217-$name" -v "$s:/solution:ro" -v "$tests:/tests:ro" "bmebench-a-$id:dev" bash -ec 'bash /solution/solve.sh; bash /tests/test.sh; cat /logs/verifier/results.json; cat /sys/fs/cgroup/memory.peak >&2' > "$name.json" 2> "$name.mem"
python3 - "$name" <<'PY'
import sys,json
r=json.load(open(sys.argv[1]+'.json'))
print(sys.argv[1],r['counts'],r['elapsed_sec'],r.get('summary',{}).get('pooled'),flush=True)
PY
