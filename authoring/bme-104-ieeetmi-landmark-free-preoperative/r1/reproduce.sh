#!/bin/bash
# Run from the benchmark root. Keep the release evidence untouched.
set -euo pipefail
id=bme-104-ieeetmi-landmark-free-preoperative
tag=bmebench-a-$id:r1
p=$PWD/authoring/$id/r1
t=$PWD/tasks/$id
out=$(mktemp -d "$p/recheck.XXXXXX")
prefix=$(basename "$out")
(cd "$t" && sha256sum -c "$p/freeze.sha256")
python3 -B "$p/winner.py"
docker build -t "$tag" "$t/environment"
cleanup() { docker rmi -f "$tag" || true; }
trap cleanup EXIT
docker run --rm --network none --memory 4g --cpus 2 "$tag" python3 smoke.py
bash "$p/audit.sh" > "$out/audit.log"
for group in dev validation; do
    seed=582916
    if [[ $group == validation ]]; then seed=$(cat "$p/unseen.seed"); fi
    for iteration in 1 2; do
        bash "$p/trial.sh" oracle "$prefix/$group-$iteration" "$seed"
        grep -qx 'reward=1.0' "$out/$group-$iteration.log"
    done
done
for mode in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop no_transfer; do
    bash "$p/trial.sh" "$mode" "$prefix/$mode"
    grep -qx 'reward=0.0' "$out/$mode.log"
done
python3 -B "$p/rescore.py" "$prefix"/{dev-1,validation-1,r0_winner,strong_competent_baseline,decoupled_or_static,no_transfer}
PYTHONPATH="$p" python3 -B - "$prefix" <<'PY'
from margins import *
for group in ('dev','validation'):
    x,y=(read(f'{sys.argv[1]}/{group}-{i}') for i in (1,2))
    assert x['cases']==y['cases']==read(f'release-{group}')['cases']
    assert all(15<=v<=24 for row in headroom(x) for v in row)
    assert all(j['worker_sec']<=120 and j['elapsed']<=150 for j in [x,y])
for name in ['strong_competent_baseline','r0_winner']:
    x=read(sys.argv[1]+'/'+name)
    assert x['committed']==90
    assert sum(not c['pass'] for c in x['cases'] if c['name'].endswith('/mean'))>=4
print('Matched the release reference and discrimination checks.')
PY
