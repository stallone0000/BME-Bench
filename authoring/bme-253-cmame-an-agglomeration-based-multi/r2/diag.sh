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
bash /private/r2/calibration/first.sh
sed -i "/^        return self.density/i\        self.p,self.a,self.c,self.e=p,a,c,e" estimate.py
PYTHONPATH=/opt/fixed:/tests:/workspace python3 -B /private/r2/diagnostic.py 2602393028' >diag.log 2>&1
head -65 diag.log
