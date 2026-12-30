#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
t=$PWD/tasks/$id
cd authoring/$id/b-controls/balanced
docker run --rm --network none --memory 3g --cpus 2 -v "$PWD/diagnose.py:/diagnose.py:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "bmebench-b-$id:verify" bash -c 'bash /solution/solve.sh && python3 -I -B /diagnose.py'
