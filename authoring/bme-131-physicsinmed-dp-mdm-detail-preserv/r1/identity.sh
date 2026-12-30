#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
root=$(dirname "$(dirname "$a")")
old=$root/easy-pool/${id}__round-0
j=$root/synth/harbor-jobs/bme-sol-bme-131-physicsinmed-dp--r0-a1-1798580604/bme-131-physicsinmed-dp-mdm-deta__sqvi5Su
out=$a/r1/r0-check
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
python3 "$a/r1/recover.py" "$j"/agent/sessions/2026/12/29/*.jsonl
for f in sampling.py SAKE.py; do cmp "$f" "$a/a-controls/r0_winner/$f"; done
docker run --rm --network none --cpus 2 --memory 3g -v "$a/a-controls/r0_winner:/solution:ro" -v "$old:/old:ro" -v "$out:/out" bmebench-a-$id:r1 bash -ec '
cp -r /old/tests /tests
cp /old/environment/*.py /workspace/
/solution/solve.sh
bash /tests/test.sh
cp /logs/verifier/* /out
grep -Fx 1.0 /out/reward.txt'
python3 - "$j/verifier/results.json" "$out/results.json" <<'PY' | tee "$a/r1/identity.log"
import sys,json
def rows(path):return [(r['id'],r.get('metrics'),r['passed']) for r in json.load(open(path))['cases']]
a,b=map(rows,sys.argv[1:])
print(len(a),len(b),sum(i==j for i,j in zip(a,b)),a[-1],b[-1])
assert a==b and len(a)==20
PY
