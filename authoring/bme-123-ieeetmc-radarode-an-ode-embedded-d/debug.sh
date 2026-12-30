#!/bin/bash
set -eu
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
a="$(dirname "$(realpath "$0")")"
t="$(realpath "$a/../../tasks/$id")"
docker run --network none --rm --cpus 2 --memory=3g -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$a/debug.py:/debug.py:ro" "bmebench-a-$id:dev" bash -c 'bash /solution/solve.sh && PYTHONPATH=/workspace:/tests python3 /debug.py'
