#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g \
    -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/regression.py:/regression.py:ro" \
    "bmebench-a-$id:dev" bash -ec '/solution/solve.sh; python3 smoke.py; python3 /regression.py' | tee "$a/repair/regression.log"
