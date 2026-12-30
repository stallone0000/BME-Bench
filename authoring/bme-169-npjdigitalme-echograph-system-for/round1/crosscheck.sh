#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
task=$PWD/../../tasks/$id
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g \
    -v "$task/tests:/tests:ro" -v "$PWD/a-controls:/controls:ro" -v "$task/solution:/solution:ro" \
    bmebench-a-$id:r1 bash -ec 'bash /solution/solve.sh; python3 /controls/crosscheck.py; python3 smoke.py' | tee results/check.log
