#!/bin/bash
set -eu
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
b=$PWD/authoring/$id/b-controls
for mode in "$@"; do
mkdir -p "$b/$mode"
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b:/controls:ro" -v "$b/$mode:/logs/verifier" bmebench-b-$id:verify bash -ec 'python3 /controls/install.py "$1"; /tests/test.sh' _ "$mode"
echo "$mode $(cat "$b/$mode/reward.txt")"
done
