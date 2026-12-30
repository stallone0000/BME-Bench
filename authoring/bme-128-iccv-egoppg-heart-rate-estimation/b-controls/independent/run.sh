#!/bin/bash
set -eu
idtask=bme-128-iccv-egoppg-heart-rate-estimation
b=$PWD/authoring/$idtask/b-controls/independent
for control in "$@"; do
 docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/tasks/$idtask/tests:/source:ro" -v "$b/$control:/candidate:ro" bmebench-b-$idtask:verify bash -ec 'cp -r /source /tests; cp /candidate/*.py /workspace; /tests/test.sh; cat /logs/verifier/results.json; cat /logs/verifier/reward.txt >&2' >"$b/$control.json" 2>"$b/$control.reward"
done
