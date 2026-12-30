#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(cd ../..;pwd)")
for control in "$@"; do
 mkdir -p "$control/logs"
 docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/../../../../tasks/$id/tests:/tests:ro" -v "$PWD/$control:/candidate:ro" -v "$PWD/$control/logs:/logs" bmebench-b-$id:verify bash -ec '
 if test -f /candidate/alignment.py; then cp /candidate/*.py /workspace; fi
 /tests/test.sh
 cat /logs/verifier/reward.txt'
done
