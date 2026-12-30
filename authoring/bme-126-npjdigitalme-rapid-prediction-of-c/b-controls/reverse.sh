#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-126-npjdigitalme-rapid-prediction-of-c
t=$(realpath "../../../tasks/$id")
mkdir -p reverse/logs
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
  -v "$t/solution:/solution:ro" -v "$PWD/reverse/logs:/logs/verifier" -v "$t/tests:/frozen:ro" \
  bmebench-b-$id:verify bash -ec 'cp -r /frozen /tests; sed -i "s/permutation(24):/permutation(24)[::-1]:/" /tests/verify.py; bash /solution/solve.sh; /tests/test.sh'
