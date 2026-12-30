#!/bin/bash
set -eu
id=bme-126-npjdigitalme-rapid-prediction-of-c
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/authoring/$id/b-controls/r1/negative.py:/negative.py:ro" bmebench-b-$id:verify python3 -IB /negative.py
