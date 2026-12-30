#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-126-npjdigitalme-rapid-prediction-of-c
t=$(realpath "../../../tasks/$id")
mkdir -p archived/logs
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
  -v "$t/solution:/solution:ro" -v "$(realpath ../repair/original):/solution/fit.inc:ro" \
  -v "$PWD/archived/logs:/logs/verifier" -v "$t/tests:/tests:ro" \
  bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; python3 smoke.py; /tests/test.sh'
