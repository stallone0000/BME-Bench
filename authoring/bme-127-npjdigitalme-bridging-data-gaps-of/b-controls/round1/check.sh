#!/bin/bash
set -eu
id=bme-127-npjdigitalme-bridging-data-gaps-of
b=$PWD/authoring/$id/b-controls/round1
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$b/cross.py:/cross.py:ro" -v "$b/logs/oracle/results.json:/expected.json:ro" bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; python3 /cross.py'
