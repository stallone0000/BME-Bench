#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
t=$(dirname "$(dirname "$(dirname "$PWD")")")/tasks/$id
docker run --rm --cpus 2 --memory 4096m --network none -v "$PWD:/analysis:ro" -v "$PWD/estimates:/estimates" -v "$t/tests:/tests:ro" "bmebench-a-$id:dev" bash -ec 'PYTHONPATH=/tests python3 /analysis/assess.py'
