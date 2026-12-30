#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm -i --network none --cpus 2 --memory 2800m -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec '/solution/solve.sh; python3 -' <<'PY'
import sys
sys.path.insert(0,'/tests')
import scans,engine
for seed in (131590,853091,467280,324159):
 for i,spec in enumerate(scans.REGIMES['wide-density'],16):
    scans.np.random.default_rng0=getattr(scans.np.random,'default_rng0',scans.np.random.default_rng)
    scans.np.random.default_rng=lambda x: scans.np.random.default_rng0(seed+i)
    scan,tr=scans.create(i,'wide-density',spec)
    print(seed,i,scans.score(scan,tr,*engine.reconstruct(scan))*1000,flush=True)
PY
