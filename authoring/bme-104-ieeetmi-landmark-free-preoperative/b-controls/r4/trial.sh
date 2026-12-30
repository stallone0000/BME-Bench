#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
b="$PWD/authoring/$id/b-controls/r4"
for variant in "$@"; do
 docker run --rm --network none --memory=4096m --cpus=2 -v "$PWD/tasks/$id/tests:/sealed:ro" -v "$b/$variant:/variant:ro" "bmebench-b-$id:verify" bash -ec '
 cp -r /sealed /tests
 bash /variant/run.sh
 /tests/test.sh >&2
 cat /logs/verifier/results.json' >"$b/$variant.json" 2>"$b/$variant.log"
done
