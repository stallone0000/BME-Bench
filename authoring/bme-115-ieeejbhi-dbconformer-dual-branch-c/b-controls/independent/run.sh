#!/bin/bash
set -eu
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
b=$PWD/authoring/$id/b-controls/independent
docker build -t bmebench-b-$id:verify tasks/$id/environment
for c in "$@"; do
mkdir -p "$b/$c/logs"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b/$c:/candidate:ro" -v "$b/$c/logs:/logs/verifier" bmebench-b-$id:verify bash -ec 'if test -e /candidate/alignment.py; then cp /candidate/*.py /workspace/; fi; /tests/test.sh' >"$b/$c/run.log" 2>&1 &
done
wait
