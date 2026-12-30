#!/bin/bash
set -eu
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
b=$PWD/authoring/$id/b-controls/blind3
for case in "$@"; do
 mkdir -p "$b/$case"
 docker run --rm --network none --memory 4g --cpus 2 -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b:/controls:ro" -v "$b/$case:/logs/verifier" bmebench-b-$id:verify bash -c 'python3 /controls/apply.py "$1"; /tests/test.sh' _ "$case"
 cat "$b/$case/reward.txt"
done
