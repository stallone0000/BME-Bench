#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-126-npjdigitalme-rapid-prediction-of-c
t=$(realpath "../../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/check.py:/check.py:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" bmebench-b-$id:verify bash -c 'bash /solution/solve.sh && PYTHONPATH=/workspace:/tests python3 /check.py'
