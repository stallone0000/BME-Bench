#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm -i --network none --memory 3g --cpus 2 -v "${1:-$t/solution}:/solution:ro" -v "$t/tests:/src:ro" bmebench-a-$id:dev bash -ec '
cp -r /src /tests
sed -i "s/392911+i/61489027+i/" /tests/scans.py
bash /solution/solve.sh
PYTHONPATH=/tests python3 -' <<'PY'
from scans import *
import engine,SAKE
measure=SAKE.Tracking.measure
def track(self,*args):
    global state
    measure(self,*args)
    state=self
SAKE.Tracking.measure=track
for i in [2,6]:
    scan,truth=make(i)
    X,K,P,B,bad=truth
    z,p=engine.reconstruct(scan)
    print(i,metrics(scan,truth,z,p),flush=True)
    err=abs(encode(z,scan['sens'])-K)
    live=scan['shot']>0
    print('largest',err.max(),np.unravel_index(err.argmax(),err.shape),'p',abs(p-P).max(),'bad accepted',np.sum(state.gain[bad]>.01),'good rejected',np.sum((state.gain<.01)&~bad&live[...,None]))
    for j in np.argsort(abs(z-X).ravel())[-4:]:
        idx=tuple(map(int,np.unravel_index(j,z.shape)))
        print(idx,abs(z-X)[idx],np.round(abs(z[:,idx[1],idx[2]]),4),np.round(abs(X[:,idx[1],idx[2]]),4))
PY
