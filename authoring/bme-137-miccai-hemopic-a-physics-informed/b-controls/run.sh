#!/bin/bash
set -eu
id=bme-137-miccai-hemopic-a-physics-informed
t=$PWD/tasks/$id
a=$PWD/authoring/$id/b-controls
for name in "$@"; do
    d=$a/$name
    mkdir -p "$d/logs"
    docker run --rm --cpus=2 --memory=3g --network=none -v "$d:/control:ro" -v "$d/logs:/logs/verifier" -v "$t/tests:/tests:ro" bmebench-b-$id:verify bash -ec '
    cp /control/*.py core/
    python3 -m compileall -q core
    /tests/test.sh' > "$d/run.log" 2>&1
    cat "$d/logs/reward.txt"
done
