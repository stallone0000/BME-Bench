#!/bin/bash
set -eu
id=bme-101-cvpr-phase-net-physics-grounded-ha
task=$PWD/tasks/$id
base=$(realpath "$(dirname "$0")")
for name in "$@"; do
    d=$base/$name
    mkdir -p "$d/logs" "$d/work"
    cp "$task/environment/"*.py "$d/work/"
    if [[ $name != nop ]]; then cp "$d/"*.py "$d/work/"; fi
    docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$task/tests:/tests:ro" -v "$d/work:/workspace:ro" -v "$d/logs:/logs" bmebench-base-neuro-signal:arm64 /tests/test.sh
    echo "$name"
    head -6 "$d/logs/verifier/results.json"
done
