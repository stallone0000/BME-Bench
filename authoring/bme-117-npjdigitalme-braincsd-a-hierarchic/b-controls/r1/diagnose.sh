#!/bin/bash
set -eu
id=bme-117-npjdigitalme-braincsd-a-hierarchic
b=$(realpath "$(dirname "$0")")
cd "$b/../../../.."
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/tasks/$id/solution:/ref:ro" -v "$b:/control:ro" bmebench-b-$id:verify bash -c 'bash /ref/solve.sh && python3 -IB /control/diagnose.py /tmp' > "$b/diagnostic.txt"
