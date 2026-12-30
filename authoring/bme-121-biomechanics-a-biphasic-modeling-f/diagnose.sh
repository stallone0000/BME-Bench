#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
docker run --rm --network none --memory 2800m --cpus 2 -v "$t/solution:/solution:ro" -v "$t/tests:/ref:ro" "bmebench-a-$id:dev" bash -ec '
/solution/solve.sh
cp /ref/bench.py .
./build.sh
sed -i "/score = np.sum/a\\        print(mode,score.round(1),x[:9])" fit.py
python3 - <<PY
import bench, fit,numpy as np
def fields(c,m,p):
 global mat
 mat=m
 return (fit.channels(c,m,np.array(p)),)
bench.fields=fields
for seed in [387451,9658713]:
 bench.SEED=seed
 c,p,_=bench.specimen(5)
 print(mat,np.argsort(c["pressure"])[[1,2,11,12]])
 print(fit.identify(c))
PY'
