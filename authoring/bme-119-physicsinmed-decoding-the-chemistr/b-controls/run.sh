#!/bin/bash
set -eu
id=bme-119-physicsinmed-decoding-the-chemistr
b=$PWD/authoring/$id/b-controls
for control in "$@"; do
 mkdir -p "$b/$control/logs"
 docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b/$control:/control:ro" -v "$b/$control/logs:/logs" bmebench-b-$id:verify bash -ec 'bash /control/apply.sh; /tests/test.sh' >"$b/$control.log" 2>&1
 cat "$b/$control/logs/verifier/reward.txt"
done
