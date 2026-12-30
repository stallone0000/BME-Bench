#!/bin/bash
set -eu
id=bme-111-ieeetmi-cross-distribution-diffusi
dir=$(cd "$(dirname "$0")" && pwd)
for name in "$@"; do
  out=$dir/$name
  docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/source:ro" -v "$out:/control:ro" bmebench-b-$id:verify bash -ec '
    cp -r /source /tests
    cp /control/*.py /workspace/
    /tests/test.sh
    cat /logs/verifier/results.json
    cat /logs/verifier/reward.txt >&2' > "$out/results.json" 2> "$out/run.log"
  echo "$name"; tail -2 "$out/run.log"
done
