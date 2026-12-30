#!/bin/bash
set -eu
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
b=$PWD/authoring/$id/b-controls/r2/corrected
for c in "$@"; do
 mkdir -p "$b/$c/logs"
 docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b/$c:/candidate:ro" -v "$b/$c/logs:/logs/verifier" bmebench-b-$id:verify bash -c 'cp /candidate/*.py /workspace/ && /tests/test.sh' > "$b/$c/run.log" 2>&1
 head -6 "$b/$c/logs/results.json"
done
