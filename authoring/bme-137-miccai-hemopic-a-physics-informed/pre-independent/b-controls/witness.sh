set -eu
cd "$(dirname "$0")"
id=bme-137-miccai-hemopic-a-physics-informed
task=$(realpath ../../../tasks/$id)
docker run --rm --network none -v "$task/solution:/solution:ro" -v "$task/tests:/tests:ro" -v "$PWD/strong:/strong:ro" bmebench-b-$id:verify bash -c '
bash /solution/solve.sh
for method in oracle strong; do
 if [ "$method" = strong ]; then cp /strong/*.py core/; fi
 echo "$method"
 PYTHONPATH=/tests python3 - <<PY
from phantom import generate
import pipeline
import numpy as np
for k in (0,5):
    d,truth=generate(k,0)
    print("regime", k+1, "truth",truth[1][16,3].tolist())
    try:
        p=pipeline.report(d)["parameters"]
        print("estimate",p[16,3].tolist(), "Vmax",p[...,1].max(), "V>13",int((p[...,1]>13).sum()))
    except Exception as e:
        print(type(e).__name__,e)
PY
done'
