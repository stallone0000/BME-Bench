#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
docker run --rm -i --network none --gpus all --memory=3g --cpus=2 -v "$PWD/../../tasks/$id/solution:/solution:ro" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; python3 smoke.py; python3 -' < audit.py | tee results/audit.log
