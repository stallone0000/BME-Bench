#!/bin/bash
set -eu
id=bme-121-biomechanics-a-biphasic-modeling-f
docker run --rm --network none --memory 4g --cpus 2 -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$PWD/authoring/$id/b-controls/current/diagnose.py:/diagnose.py:ro" bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; mkdir /tmp/check; python3 -IB /diagnose.py /tmp/check'
