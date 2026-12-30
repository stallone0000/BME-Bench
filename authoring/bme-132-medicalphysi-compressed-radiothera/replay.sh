#!/bin/bash
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
cd "$A/../.."
id="$(basename "$A")"
trial=synth/harbor-jobs/bme-sol-bme-132-medicalphysi-com-r0-a1-1798578939/bme-132-medicalphysi-compressed__bhbcq7b
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 \
    -v "$A/a-controls/r0_winner:/solution:ro" -v "$PWD/easy-pool/${id}__round-0:/archive:ro" \
    "bmebench-a-$id:r1" bash -ec '
        cp -R /archive/tests /tests
        cp -R /archive/environment/. /workspace/
        bash /solution/solve.sh
        python3 smoke.py >&2
        bash /tests/test.sh >&2
        cat /logs/verifier/results.json
        echo reward $(cat /logs/verifier/reward.txt) >&2' \
    > "$A/r1-evidence/archived.json" 2>"$A/r1-evidence/archived.log"
python3 - "$A/r1-evidence/archived.json" "$trial/verifier/results.json" <<'PY'
import sys,json
a,b=[json.load(open(p)) for p in sys.argv[1:]]
for key in ('counts','families','complete','cases','metrics'):
    assert a[key]==b[key],key
assert a['complete'] and a['counts']['pass']==12
print('Archived replay matches all twelve trial rows and all summary values.')
PY
