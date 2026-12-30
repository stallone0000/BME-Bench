#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r1
cd "$a/r1"
docker build --network none -t "$tag" "$t/environment"
docker run --rm --network none --memory 3g --cpus 2 -v "$t/solution:/solution:ro" "$tag" bash -ec 'python3 smoke.py; bash /solution/solve.sh; python3 smoke.py' | tee final-smoke.log
./identity.sh
./physics.sh | tee final-probe.log
./run-final.sh | tee gate.log
python3 "$a/audit.py"
python3 confirm.py
docker rmi -f "$tag" || true
