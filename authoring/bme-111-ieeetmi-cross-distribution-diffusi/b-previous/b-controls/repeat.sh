#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
t="$here/../../../tasks/bme-111-ieeetmi-cross-distribution-diffusi"
docker run --rm --network none --cpus 2 -v "$t/solution:/solution:ro" -v "$t/environment:/starter:ro" -v "$t/tests:/source:ro" bmebench-base-imaging-gpu:arm64 bash -ec '
 mkdir -p /workspace
 cp -r /source /tests
 cp /starter/* /workspace/
 bash /solution/solve.sh
 /tests/test.sh
 cat /logs/verifier/results.json
' > "$here/repeat.json"
