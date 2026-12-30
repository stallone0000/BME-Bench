#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
id=${PWD##*/}
task=$(realpath "../../tasks/$id")
for variant in starter oracle; do
 docker run --rm --network none --cpus 2 --memory 4g -v "$task/solution:/solution:ro" bmebench-a-$id:r1 bash -ec '
   if [[ $1 == oracle ]]; then /solution/solve.sh; fi
   ./build.sh && python3 smoke.py' bash "$variant" 2>&1 | tee "r1/logs/smoke-$variant.log"
done
