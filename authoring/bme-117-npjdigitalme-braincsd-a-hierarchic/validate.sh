#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$a/../../tasks/$id"
docker run --rm --memory 3g --memory-swap 3g --cpus 2 --network none -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/integrity.py:/validate.py:ro" "${1:-bmebench-a-$id:r1}" bash -ec 'bash /solution/solve.sh; python3 /validate.py'
