#!/bin/bash
set -eu
id=bme-103-ieeetpami-physmle-generalizable-an
base=$PWD/authoring/$id/b-controls
task=$PWD/tasks/$id
mkdir -p "$base/$1/log"
docker run --rm --network none --cpus 2 --memory 4096m -v "$task/tests:/tests:ro" -v "$base/$1/log:/logs/verifier" -v "$base/$1/work:/workspace:ro" -w /workspace bmebench-base-physics-robotics:arm64 bash /tests/test.sh
cat "$base/$1/log/reward.txt"
