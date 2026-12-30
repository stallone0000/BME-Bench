#!/bin/bash
set -euo pipefail
id=bme-104-ieeetmi-landmark-free-preoperative
cd "$(dirname "$0")/../../.."
a=$PWD/authoring/$id
t=$PWD/tasks/$id
docker run --rm --network none --cpus 2 --memory 4g --memory-swap 4g -v "$a/r3/prior:/hidden:ro" -v "$a/a-controls/harmonic-r3:/apply:ro" -v "$t/environment:/starter:ro" -w /workspace bmebench-base-imaging-gpu:arm64 bash -ec '
cp -r /starter/. .
cp -r /hidden /tests
cp /tests/engine.py .
bash /apply/run.sh >&2
bash /tests/test.sh >&2
cat /logs/verifier/reward.txt >&2
cat /logs/verifier/results.json'
