#!/bin/bash
set -eu
r=$(dirname "$(realpath "$0")")
a=$(dirname "$r")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --cpus 2 --memory 4g -v "$t/solution:/solution:ro" -v "$t/tests:/src:ro" -v "$r:/audit:ro" -e PYTHONPATH=/workspace:/src "bmebench-a-$id:r2" bash -ec 'bash /solution/solve.sh; python3 /audit/check.py; python3 /audit/invariants.py'
