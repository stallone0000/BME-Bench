#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-127-npjdigitalme-bridging-data-gaps-of
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD:/ctrl:ro" -v "$PWD/../../../../tasks/$id/tests:/tests:ro" -v "$PWD/../../../../tasks/$id/solution:/solution:ro" bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; python3 -IB /ctrl/cross.py'
