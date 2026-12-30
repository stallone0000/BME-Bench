#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
docker run --rm --network none --memory 3g --cpus 2 -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$a/upstream-repo/HemoPIC/models:/original:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec '
bash /solution/solve.sh
python3 smoke.py
python3 -Werror /controls/validate.py
PYTHONPATH=/tests python3 -Werror - <<PY
from experiment import batch as generate
from pipeline import report
for k in (0,5):
    data,truth=generate(k,0)
    p=report(data)["parameters"]
    print(k+1,p[16,3],p[...,1].max())
    assert p[...,1].max()<=13
PY'
