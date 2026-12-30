#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$a/../../tasks/$id
name=$1
mode=$2
out=$a/recheck/$name
mkdir -p "$out"
docker run --rm --network none --memory=3g --cpus=2 -v "$t/tests:/tests:ro" -v "${3:-$t/tests/panels.py}:/tests/panels.py:ro" -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$out:/logs/verifier" bmebench-a-$id:dev bash -ec '
if [ "$1" = oracle ]; then bash /solution/solve.sh; else bash /controls/"$1"/apply.sh; fi
time bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak
' _ "$mode" > "$out/log" 2>&1
cat "$out/log"
python3 - "$out" <<'PY'
import json,sys
for c in json.load(open(sys.argv[1]+'/results.json'))['cases']:
 if 'means' in c:print(c['name'],*(round(x,5) for x in c['means'].values()))
 if 'value' in c:print(c['name'],c['value'])
PY
