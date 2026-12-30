#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath ../../tasks/$id)
out=$PWD/results/r4/$1
mkdir -p "$out"
candidate=$PWD/a-controls/r4/$2
if [[ $2 == oracle ]]; then candidate=$task/solution; fi
extra=()
if [[ ${3:-} ]]; then
 sed "s/837911+997/$3+997/" "$task/tests/phantom.py" > "$out/phantom.py"
 extra=(-v "$out/phantom.py:/tests/phantom.py:ro")
fi
docker run --rm --network none --cpus 2 --cpuset-cpus 5-9,15-19 --memory 3g --memory-swap 3g -v "$task/tests:/tests:ro" "${extra[@]}" -v "$candidate:/candidate:ro" -v "$out:/logs/verifier" bmebench-a-$id:dev bash -ec '
if test -f /candidate/solve.sh; then bash /candidate/solve.sh; elif test -f /candidate/alignment.py; then cp /candidate/*.py .; fi
start=$(date +%s.%N)
bash /tests/test.sh
python3 -c "import time; print(time.time()-$start)" >/logs/verifier/seconds
cat /logs/verifier/reward.txt' >"$out/log" 2>&1
