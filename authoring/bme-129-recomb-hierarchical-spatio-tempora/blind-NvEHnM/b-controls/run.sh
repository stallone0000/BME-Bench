#!/bin/bash
set -eu
id=bme-129-recomb-hierarchical-spatio-tempora
a=$PWD/authoring/$id
for mode in "$@"; do
mkdir -p "$a/b-runs/$mode"
docker run --rm --network none --cpus 2 --memory=3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$a/b-controls:/controls:ro" -v "$a/b-runs/$mode:/logs/verifier" bmebench-b-$id:verify bash -ec "bash /controls/install.sh $mode; /tests/test.sh" > "$a/b-runs/$mode/log" 2>&1
done
