#!/bin/bash
set -eu
c=$(dirname "$(realpath "$0")")
id=bme-132-medicalphysi-compressed-radiothera
t=$(realpath "$c/../../../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$c:/audit:ro" bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /audit/check.py'
