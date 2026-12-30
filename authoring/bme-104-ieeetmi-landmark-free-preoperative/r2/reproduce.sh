#!/bin/bash
# Run from benchmark root. Emit separate logs and keep the frozen evidence.
set -euo pipefail
id=bme-104-ieeetmi-landmark-free-preoperative
tag=bmebench-a-$id:r2
p=$PWD/authoring/$id/r2
t=$PWD/tasks/$id
out=$(mktemp -d "$p/recheck.XXXXXX")
prefix=$(basename "$out")
(cd "$t" && sha256sum -c "$p/freeze.sha256")
(cd "$p/../a-controls" && sha256sum -c "$p/controls.sha256")
python3 -B "$p/recover.py"
docker build -t "$tag" "$t/environment"
cleanup() { docker rmi -f "$tag" || true; }
trap cleanup EXIT
docker run --rm --network none --memory 4g --cpus 2 "$tag" python3 smoke.py
bash "$p/audit.sh" 947263 "$(cat "$p/unseen.seed")" > "$out/audit.log"
diff "$p/audit.log" "$out/audit.log"
for group in dev validation; do
    seed=947263
    if [[ $group == validation ]]; then seed=$(cat "$p/unseen.seed"); fi
    for iteration in 1 2; do
        bash "$p/trial.sh" oracle "$prefix/$group-$iteration" "$seed"
        grep -qx 'reward=1.0' "$out/$group-$iteration.log"
    done
done
for mode in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop instantaneous; do
    bash "$p/trial.sh" "$mode" "$prefix/$mode"
    grep -qx 'reward=0.0' "$out/$mode.log"
done
python3 -B "$p/rescore.py" "$prefix"/{dev-1,validation-1,r1_winner,strong_competent_baseline,decoupled_or_static,standalone_bypass,nop,instantaneous}
PYTHONPATH="$p" python3 -B - "$prefix" <<'PY'
import sys
from rescore import read
prefix=sys.argv[1]+'/'
for group in ('dev','validation'):
    x,y=[read(prefix+group+'-'+j) for j in ('1','2')]
    assert x['cases']==y['cases']==read(group)['cases']
    assert all(15<=m<=24 for row in x['margins'] for m in row)
assert len(read(prefix+'strong_competent_baseline')['failed'])>=4
winner=read(prefix+'r1_winner')
assert sum(x[1] for x in winner['scores'][:4])/126>.111
assert sum(x[2] for x in winner['scores'][:4])/126>.0845
PY
