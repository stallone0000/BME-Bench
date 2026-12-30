#!/bin/bash
set -eu
id=bme-120-ieeejbhi-codephys-robust-video-bas
b=$(realpath "$(dirname "$0")")
for mode in "$@"; do
 mkdir -p "$b/$mode"
 docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b:/controls:ro" -v "$b/$mode:/logs/verifier" bmebench-b-$id:verify bash -ec "python3 /controls/install.py $mode; python3 -m py_compile pulse.py spatial.py; /tests/test.sh"
 cat "$b/$mode/reward.txt"
done
