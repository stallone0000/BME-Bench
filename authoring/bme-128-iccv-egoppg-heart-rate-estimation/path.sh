#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
docker run --rm --network none --memory 3g --cpus 2 -v "$PWD/check-path.py:/check.py:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec 'python3 smoke.py; /solution/solve.sh; python3 smoke.py; python3 /check.py'
