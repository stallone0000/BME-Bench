#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-117-npjdigitalme-braincsd-a-hierarchic
root=$(realpath ../../../..)
for case in "$@"; do
 mkdir -p "$case/log"
 docker run --rm --network none --cpus 2 --memory 4096m -v "$root/tasks/$id/tests:/tests:ro" -v "$PWD/$case:/control:ro" -v "$PWD/$case/log:/logs/verifier" bmebench-b-$id:verify bash -c 'if compgen -G "/control/*.py" >/dev/null; then cp /control/*.py .; fi; /tests/test.sh' >"$case/output" 2>&1
 cat "$case/log/reward.txt"
done
