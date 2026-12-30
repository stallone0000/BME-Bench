#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
docker run --rm --network none --memory 3g --cpus=2 -v "$PWD/../../../../tasks/$id:/audit:ro" -v "$PWD/../../../../tasks/$id/tests:/tests:ro" -v "$PWD:/controls:ro" "bmebench-b-$id:verify" bash -ec 'bash /audit/solution/solve.sh; python3 /controls/diagnose.py; cat /sys/fs/cgroup/memory.peak' > physics.log
