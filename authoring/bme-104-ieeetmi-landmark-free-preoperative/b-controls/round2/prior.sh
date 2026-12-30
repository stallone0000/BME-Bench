#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
b=$PWD/authoring/$id/b-controls/round2
t=$PWD/tasks/$id
for mode in "$@"; do
docker run --rm --network none --cpus 2 --memory 4g --memory-swap 4g -v "$b/../previous.0KDw:/hidden:ro" -v "$b/$mode:/apply:ro" -v "$t/environment:/starter:ro" -w /workspace bmebench-base-imaging-gpu:arm64 bash -ec '
cp -r /starter/. .
cp -r /hidden /tests
bash /apply/run.sh >&2
bash /tests/test.sh >&2
cat /logs/verifier/reward.txt >&2
cat /logs/verifier/results.json' >"$b/prior-$mode.json" 2>"$b/prior-$mode.log"
done
