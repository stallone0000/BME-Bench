#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
archive=$PWD/../../easy-pool/${id}__round-0
(cd a-controls/r0_winner && sha256sum -c SHA256SUMS)
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g \
    -v "$archive/tests:/tests:ro" -v "$PWD/a-controls/r0_winner:/control:ro" \
    bmebench-a-$id:r1 bash -ec '/control/solve.sh; bash /tests/test.sh; cat /logs/verifier/results.json' >results/replay.json
python3 - <<'PY'
import json
original=json.load(open('HARBOR-SOL62M-R0.json'))['attempts'][0]['trial_dir']
old=json.load(open(original+'/verifier/results.json'))
new=json.load(open('results/replay.json'))
assert new['reward']==old['reward']==1 and new['counts']==old['counts']
assert new['summary']['pooled_means']==old['summary']['pooled_means']
x,y=(d['summary']['regime_means'] for d in (old,new))
err=max(abs(x[i][k]-y[i][k]) for i in x for k in x[i])
assert err<1e-12
print(new['counts'],'max regime deviation',err)
PY
