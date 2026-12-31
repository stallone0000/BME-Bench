#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
name=sql-bme253-pilot-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --name "$name" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:r2" bash -ec '
bash /solution/solve.sh
PYTHONPATH=/opt/fixed:/tests:/workspace python3 -B - <<"PY"
import verify,estimate
from verify import generate_regime,REGIMES,compute_metrics
import numpy as np
for i in [1,6,4,7]:
    for seed in [2602393028,6049327,1455954595]:
        verify.SEED=seed
        inputs,t=generate_regime(REGIMES[i])
        q=estimate.recover(**inputs)
        m=compute_metrics(q,t["q_true"],0*t["v_true_7"],0*t["v_true_7"],t["failed_shot"],t["shadow_shot"])
        print(i,seed,*["%.7f"%x for x in m.values()],flush=True)
PY' > pilot.log
