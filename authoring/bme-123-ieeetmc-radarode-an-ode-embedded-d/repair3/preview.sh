#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(realpath ..)")
t=$(realpath "../../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 3g -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD:/work:ro" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; python3 /work/preview.py' >"$1"
