#!/bin/bash
set -eu
docker run --rm --network none --memory 2800m --cpus 2 -v "$T/tests:/tests:ro" -v "${1:-$T/solution}:/solution:ro" -v "$A/calibration/trial.py:/trial.py:ro" "$IMG" sh -c 'sh /solution/solve.sh && python3 /trial.py'
