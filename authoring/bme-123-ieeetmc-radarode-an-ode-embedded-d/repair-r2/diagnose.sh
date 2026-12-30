#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$here")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --cpus 2 --memory 4096m --network none -v "$here/prior/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$here/inspect_estimates.py:/probe.py:ro" -v "$here/estimates:/out" "bmebench-a-$id:dev" bash -ec 'bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /probe.py "$@"' _ "$@"
