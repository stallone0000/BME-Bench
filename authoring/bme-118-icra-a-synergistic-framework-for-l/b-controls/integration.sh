#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-118-icra-a-synergistic-framework-for-l
for mode in missing symlink fifo estimator_only controller_only; do
    dir=${SET:-qualified}/$mode
    mkdir -p "$dir"
    docker run --rm --network none --cpus 2 -m 3g -v "$PWD/../../../tasks/$id/tests:/frozen:ro" bmebench-b-$id:verify bash -ec '
        case "$1" in
            missing) rm wbc/control_node.py;;
            symlink) ln -sf /opt/rig/wbc/cosserat.py wbc/cosserat.py;;
            fifo) rm wbc/control_node.py; mkfifo wbc/control_node.py;;
            estimator_only) echo >>wbc/cosserat.py;;
            controller_only) echo >>wbc/control_node.py;;
        esac
        cp -r /frozen /tests
        /tests/test.sh >&2
        cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak >&2
        cat /logs/verifier/results.json' -- "$mode" > "$dir/results.json" 2>"$dir/log"
    python3 - "$dir" <<'PY'
import json,sys
from pathlib import Path
path=Path(sys.argv[1])
data=json.loads((path/'results.json').read_text())
assert (path/'log').read_text().splitlines()[-2]=='0.0'
cases=data['cases']
if path.name.endswith('_only'):
    unchanged='cosserat.py' if path.name=='controller_only' else 'control_node.py'
    assert cases[0]=={'name':'integration','pass':False,'unchanged':[unchanged]}
    assert cases[1:]==json.loads((path.parent/'nop/results.json').read_text())['cases'][1:]
else:
    assert len(cases)==1 and cases[0]['name']=='worker' and not cases[0]['pass']
    assert cases[0]['error'].startswith('invalid ')
print(path.name,data['counts'])
PY
done
