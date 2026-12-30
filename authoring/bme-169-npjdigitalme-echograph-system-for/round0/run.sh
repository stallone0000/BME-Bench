#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
task=$PWD/../../tasks/$id
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g \
  -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" \
  "bmebench-a-$id:dev" bash -ec "$1; cat /sys/fs/cgroup/memory.peak"
