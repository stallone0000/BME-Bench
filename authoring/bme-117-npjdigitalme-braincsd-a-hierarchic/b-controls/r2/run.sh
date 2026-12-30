#!/bin/bash
set -eu
id=bme-117-npjdigitalme-braincsd-a-hierarchic
b=$(realpath "$(dirname "$0")")
cd "$b/../../../.."
for name in "$@"; do
mkdir -p "$b/$name/logs"
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b/$name:/control:ro" -v "$b/$name/logs:/logs/verifier" bmebench-b-$id:verify bash -c 'for f in /control/*.py; do if test -f "$f"; then cp "$f" .; fi; done; if test -f standalone.py; then python3 standalone.py && test -s predictions.npz || exit 1; fi; /tests/test.sh' > "$b/$name/run.log" 2>&1
cat "$b/$name/logs/reward.txt"
done
