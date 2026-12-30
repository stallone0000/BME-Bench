#!/bin/bash
set -eu
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
b=$(dirname "$(realpath "$0")")
mkdir -p "$b/replay"
docker run --rm --gpus all --network none --memory 3g --cpus 2 -v "$b/precision:/tests:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$b/replay:/logs/verifier" bmebench-b-$id:verify bash -ec '/solution/solve.sh; /tests/test.sh; cat /sys/fs/cgroup/memory.peak >/logs/verifier/peak'
