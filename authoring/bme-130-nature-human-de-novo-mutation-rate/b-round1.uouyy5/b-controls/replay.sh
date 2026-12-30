#!/bin/bash
set -euo pipefail
id=bme-130-nature-human-de-novo-mutation-rate
cd "$(dirname "$0")"/../../..
root=$PWD
b=$root/authoring/$id/b-controls
t=$root/tasks/$id
tag=bmebench-b-$id:verify
docker build -q -t "$tag" "$t/environment"
trap 'docker rmi -f "$tag" || true' EXIT
for mode in "$@"; do
    mkdir -p "$b/$mode/log"
    python3 "$b/make.py" "$mode"
    docker run --rm --network none --cpus 2 --memory 4g -v "$b/$mode/log:/logs/verifier" -v "$t/tests:/source:ro" -v "$b/$mode/src:/workspace:ro" "$tag" bash -c 'cp -r /source /tests; /tests/test.sh; cat /logs/verifier/reward.txt'
done
