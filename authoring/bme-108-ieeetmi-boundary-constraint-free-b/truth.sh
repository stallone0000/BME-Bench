#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
docker run --rm -i --network none --memory=3g --cpus=2 -v "$a/../../tasks/$id/tests":/tests:ro bmebench-a-$id:dev python3 -B - <<'PY'
import sys
sys.path.insert(0,'/tests')
from grade import *
for i in range(12):
    inp,case=generate(i)
    X,t,f,m,K,v,U,h,sig,fid,w=case
    D=U.reshape(2,-1).T
    raw=' '.join(map(str,np.vstack([K@D,D]).ravel())).encode()
    row=evaluate(raw,case)
    print(i,not row['failed'],*row['physics'].values())
    assert not row['failed'] and max(row['metrics'].values())==0
    assert 200<=len(X)<=600 and 100<=m<=300 and v.min()>0 and abs(X).max()<300
    assert np.all((cross(X,f)*X[f].mean(1)).sum(1)>0)
PY
