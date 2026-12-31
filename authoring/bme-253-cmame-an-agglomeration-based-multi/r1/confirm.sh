#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$here")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r1
name=sql-bme253-confirm-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --name "$name" -v "$a:/evidence/authoring/$id:ro" -v "$t:/evidence/tasks/$id:ro" "$tag" bash -ec '
  cd "/evidence/authoring/$1/r1"
  python3 -B - <<"PY"
import numpy as np,sys,json
from verify import read,controls,limits,task,here
sys.path[:0]=[str(task/"tests"),"/opt/fixed"]
import bench
assert limits==[bench.POOL,bench.WORST]
for name in ["dev1","dev2","freshA","freshB"]+controls:
    r=read(name)
    if "pooled" in r:
        d=json.loads(next(l for l in (here/(name+".log")).read_text().splitlines() if l.startswith("{")))
        q=np.array(d["regimes"])
        passed=(q.mean(0)<=bench.POOL).all() and (q<=bench.WORST).all()
        assert float(passed)==r["reward"]
        assert np.array_equal(q.mean(0),d["pooled"])
        assert np.array_equal(q.max(0),d["worst"])
        print(name,float(passed),"regimes with misses",r["failed_regimes"],"failed pooled axes",sum(q.mean(0)>bench.POOL))
    else:
        print(name,r["reward"],"transfer reproduction failure")
PY' bash "$id" > "$here/confirm.log"
cat "$here/confirm.log"
