#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-128-iccv-egoppg-heart-rate-estimation
tests=$PWD/../../../tasks/$id/tests
docker run --rm --network none --cpus 2 --memory 4g -v "$tests:/source:ro" -v "$PWD/$1:/candidate:ro" bmebench-b-$id:verify bash -c '
cp -r /source /tests
cp /candidate/*.py /workspace/
bash /tests/test.sh
cat /logs/verifier/reward.txt > /dev/stderr
cat /logs/verifier/results.json' >"$1.json"
