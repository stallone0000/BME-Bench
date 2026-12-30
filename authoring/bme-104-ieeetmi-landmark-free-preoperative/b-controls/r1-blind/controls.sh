#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
a="$PWD/authoring/$id"
b="$a/b-controls/r1-blind"
for mode in "$@"; do
 docker run --rm --cpus 2 --memory 4g --network none -v "$PWD/tasks/$id/tests:/frozen:ro" -v "$b:/private:ro" -v "$a/a-controls/r0_winner/models:/winner:ro" "bmebench-b-$id:verify" bash -ec '
 cp -r /frozen /tests
 case "$1" in
 archived) cp /winner/*.py models/ ;;
 standalone-bypass) cp /private/bypass.py engine.py; python3 -m py_compile engine.py ;;
 nop) ;;
 static|strong-competent-baseline)
 cp /private/classical.py models/
 sed -i "/raise NotImplementedError/c\        from .classical import match\n        return match(frame)" models/matching.py
 if [[ "$1" == static ]]; then
 sed -i "/raise NotImplementedError/c\        return initial[0],np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(16)" models/deform.py
 else
 sed -i "/raise NotImplementedError/c\        from .classical import solve\n        return solve(frame,initial)" models/deform.py
 fi ;;
 esac
 bash /tests/test.sh >&2
 cat /logs/verifier/results.json
 cat /logs/verifier/reward.txt >&2' _ "$mode" > "$b/$mode.json" 2>"$b/$mode.log"
 cat "$b/$mode.log"
done
