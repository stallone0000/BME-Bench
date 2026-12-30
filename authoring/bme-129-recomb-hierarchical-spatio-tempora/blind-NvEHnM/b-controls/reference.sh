#!/bin/bash
set -eu
id=bme-129-recomb-hierarchical-spatio-tempora
a=$PWD/authoring/$id
for mode in oracle strong; do
(
mkdir -p "$a/b-runs/reference-$mode"
if [[ $mode = oracle ]]; then cmd='bash /solution/solve.sh'; else cmd='bash /controls/install.sh strong'; fi
docker run --rm --network none --cpus 2 --memory=3g -v "$a/b-prior/tests:/tests:ro" -v "$a/b-controls:/controls:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$a/b-runs/reference-$mode:/logs/verifier" bmebench-b-$id:verify bash -ec "$cmd; /tests/test.sh" > "$a/b-runs/reference-$mode/log" 2>&1
) &
done
wait
