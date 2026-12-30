#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
b=$PWD/authoring/$id/b-controls
mkdir -p "$b/$1/log"
opts=()
if [ "$1" != nop ]; then
for f in decoder.py evaluation_hook.py; do opts+=(-v "$b/$1/$f:/workspace/$f:ro"); done
fi
docker run --rm --network none --memory=3g --cpus=2 -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b/$1/log:/logs/verifier" "${opts[@]}" bmebench-b-$id:verify /tests/test.sh
cat "$b/$1/log/reward.txt"
