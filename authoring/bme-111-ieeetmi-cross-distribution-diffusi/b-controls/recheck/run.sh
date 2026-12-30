#!/bin/bash
set -eu
id=bme-111-ieeetmi-cross-distribution-diffusi
base="$PWD/authoring/$id/b-controls/recheck"
out="$base/$1"
mkdir -p "$out/logs/verifier"
args=()
for f in leapCT.py detector.py; do
  if test -f "$out/$f"; then args+=(-v "$out/$f:/workspace/$f:ro"); fi
done
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$out/logs:/logs" "${args[@]}" bmebench-b-$id:verify bash -c 'cp -r /hidden /tests; trap "chmod 755 /logs/verifier" EXIT; bash /tests/test.sh'
