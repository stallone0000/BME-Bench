#!/bin/bash
set -eu
id=bme-130-nature-human-de-novo-mutation-rate
b=$PWD/authoring/$id/b-controls/blind
for mode in "$@"; do
 docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/frozen:ro" -v "$b:/control:ro" -v "$b/winner:/solution:ro" bmebench-b-$id:verify bash -ec '
 cp -r /frozen /tests
 case "$1" in
 winner) bash /solution/solve.sh ;;
 bypass) cp /control/static.py panel.py; python3 -m py_compile panel.py ;;
 static) cat /control/static.py >> inheritance.py; echo "def measure(p,*args): return p.risk" >> consistency.py ;;
 strong) cat /control/strong.py >> inheritance.py; cat /control/emission.py >> consistency.py ;;
 esac
 /tests/test.sh >&2
 cat /logs/verifier/reward.txt >&2
 cat /logs/verifier/results.json
 ' _ "$mode" >"$b/$mode.json" 2>"$b/$mode.log"
done
