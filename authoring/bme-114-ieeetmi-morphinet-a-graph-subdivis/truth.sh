#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
docker run --rm -i --network none --cpus 2 --memory 3g -v "$PWD/../../tasks/$id/tests:/tests:ro" "bmebench-a-$id:dev" python3 - <<'PY'
import sys
sys.path.insert(0,'/tests')
from phantom import *
from model.geometry import rest_mesh
mesh=rest_mesh()
exec('def geometry'+open('/tests/verify.py').read().split('def geometry')[1].split('def score')[0])
for i,k in enumerate(REGIMES):
 d,v=generate(i,mesh)
 for f in mesh[2:4]:
    n=f.max()+1
    print(k,n,*geometry(d['xyz'][:n],v[:,:n],f))
PY
