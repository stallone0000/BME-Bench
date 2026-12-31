#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
name=sql-bme253-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --name "$name" -v "$t/solution:/solution:ro" -v "$a:/private:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:r2" bash -ec '
bash /solution/solve.sh
python3 smoke.py
export PYTHONPATH=/opt/fixed:/tests:/workspace
python3 -B /private/audit.py
python3 -B /private/r2/audit_scores.py
python3 -B /private/r2/audit_optics.py' >smoke.log 2>&1
cat smoke.log
