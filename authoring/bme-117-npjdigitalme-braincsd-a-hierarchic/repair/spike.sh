#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
id=$(basename "$PWD")
t="$(realpath ../../tasks/$id)"
sed 's/\[(1,1,\[0,3,5,7,9\]),(3/[(3/' b-controls/r1/diagnose.py >repair/spike.py
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD/repair/spike.py:/diag.py:ro" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; python3 -IB /diag.py /tmp' >repair/spike.txt
