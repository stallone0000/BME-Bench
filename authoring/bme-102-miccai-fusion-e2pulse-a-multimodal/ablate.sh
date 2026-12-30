#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
T="$(realpath "../../tasks/$id")"
docker run --rm --network none --cpus 2 --memory 2800m -v "$PWD/ablate.py:/ablate.py:ro" \
    -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" "bmebench-a-$id:dev" \
    bash -ec '/solution/solve.sh; python3 smoke.py; PYTHONPATH=/workspace:/tests python3 /ablate.py' | tee checks/ablation.log
