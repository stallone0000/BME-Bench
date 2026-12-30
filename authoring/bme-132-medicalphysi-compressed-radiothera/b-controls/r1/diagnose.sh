#!/bin/bash
set -eu
id=bme-132-medicalphysi-compressed-radiothera
b=$PWD/authoring/$id/b-controls/r1
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$b:/b:ro" bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; PYTHONPATH=/tests:/workspace python3 -u /b/diagnose.py' >"$b/diagnostic.jsonl"
