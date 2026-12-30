#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$here")
t=$(dirname "$(dirname "$a")")/tasks/$(basename "$a")
mode=$1
suite=${2:-dev}
rep=${3:-1}
prefix="$a/records/r1/$mode-$suite-$rep"
SUITE=$suite "$here/docker.sh" '
if [[ $1 == oracle ]]; then
    bash /solution/solve.sh
    python3 smoke.py >&2
else
    bash "/controls/$1.sh"
fi
bash /tests/test.sh
cat /logs/verifier/results.json
printf "reward=" >&2
cat /logs/verifier/reward.txt >&2
printf "peak_bytes=" >&2
cat /sys/fs/cgroup/memory.peak >&2
' "$mode" >"$prefix.json" 2>"$prefix.log"
cat "$prefix.log"
python3 - "$prefix.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print(sys.argv[1],r['counts'],r.get('elapsed_sec'))
for c in r['cases']:
 if c['name'] in ('worst_preview','mean'): print(c['family'],[round(n,2) for n in c['detail']['headroom_pct'].values()])
 elif not c['passed']:print(c['family'],c['detail'])
PY
