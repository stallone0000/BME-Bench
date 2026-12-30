#!/bin/bash
set -eu
idtask=bme-128-iccv-egoppg-heart-rate-estimation
b=$PWD/authoring/$idtask/b-controls/independent
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/authoring/$idtask/b-controls/independent/initial/tests:/source:ro" -v "$PWD/tasks/$idtask/solution:/candidate:ro" bmebench-b-$idtask:verify bash -ec "cp -r /source /tests; sed -i 's/.95 if r==11 else .65/$2 if r==11 else $1/' /tests/captures.py; cp /candidate/*.py /workspace; /tests/test.sh; cat /logs/verifier/results.json" >"$b/pilot-$1.json"
