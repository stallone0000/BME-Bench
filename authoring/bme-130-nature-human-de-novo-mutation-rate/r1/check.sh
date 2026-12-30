#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
id=$(basename "$(dirname "$r")")
t=$(dirname "$(dirname "$(dirname "$r")")")/tasks/$id
docker run --rm --pull never --network none --cpus 2 --memory 4g -v "$t/solution:/solution:ro" -v "$r:/audit:ro" -v "$t/tests:/src:ro" "bmebench-a-$id:r1" bash -ec '
 bash /solution/solve.sh
 export PYTHONPATH=/workspace:/src
 python3 /audit/check.py
 if test -f /audit/negative.py; then python3 /audit/negative.py; fi
' | tee "$r/check.log"
