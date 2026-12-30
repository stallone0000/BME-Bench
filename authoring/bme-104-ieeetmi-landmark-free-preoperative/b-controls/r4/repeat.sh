#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
b="$PWD/authoring/$id/b-controls/r4"
docker run --rm --network none --memory=4096m --cpus=2 -v "$PWD/tasks/$id/tests:/sealed:ro" -v "$PWD/tasks/$id/solution:/solution:ro" "bmebench-b-$id:verify" bash -ec '
 cp -r /sealed /tests
 bash /solution/solve.sh
 /tests/test.sh >&2
 cat /logs/verifier/results.json' >"$b/repeat.json" 2>"$b/repeat.log"
