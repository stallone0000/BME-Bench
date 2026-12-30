#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(realpath ..)
i=${a##*/}
t=$(realpath ../../../tasks/$i)
suite=${3:-$t/tests}
case "$suite" in
  /*) ;;
  *) suite=$PWD/$suite;;
esac
name=sql-229-r2-$$
mkdir -p "$1"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --name "$name" --network none --memory 4g -v "$suite:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$PWD/$1:/logs/verifier" bmebench-a-$i:r2 \
  bash -ec "bash $2; bash /tests/test.sh; cat /logs/verifier/reward.txt" > "$1/run.log" 2>&1
python3 - "$1" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]+'/results.json'))
print(sys.argv[1],d['reward'],d['counts'],d.get('elapsed_sec'),d.get("summary",{}).get("resource",{}).get("sum_max_rss_kib"))
for k in ['pooled','worst']: print(k,d.get("summary",{}).get(k))
print([x for x in d['cases'] if not x['passed']][:2])
PY
