#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
id=bme-251-miccai-mind-the-detail-uncovering
a=$PWD/authoring/$id
t=$PWD/tasks/$id
label=$1
candidate=$2
tests="$t/tests"
if [[ $# -gt 2 ]]; then
    tests="$a/r1/$label/tests"
    mkdir -p "$tests"
    cp -p "$t/tests/"* "$tests/"
    sed -i "s/int = 804332/int = $3/;s/int = 558101/int = $4/" "$tests/suite_gen.py"
fi
out=$a/r1/$label/logs
mkdir -p "$out"
if [[ $candidate == oracle ]]; then
    script="bash /solution/solve.sh"
    source="$t/solution:/solution:ro"
else
    script="cp /control.py /workspace/method.py"
    source="$a/a-controls/$candidate/method.py:/control.py:ro"
fi
"$a/r1/docker.sh" "$script; sha256sum method.py; time bash /tests/test.sh; cat /logs/verifier/reward.txt" -v "$tests:/tests:ro" -v "$out:/logs/verifier" -v "$source" 2>&1 | tee "$out/run.log"
python3 - "$out/results.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print(r['counts'], r.get('meta'), [i['name'] for i in r['cases'] if not i['pass']])
PY
