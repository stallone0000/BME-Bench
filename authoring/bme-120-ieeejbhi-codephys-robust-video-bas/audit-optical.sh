#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
image="bmebench-a-$id:dev"
docker run --rm --network none --memory 2800m --memory-swap 2800m --cpus 2 \
    -v "$task/tests:/tests:ro" -v "$PWD/optical/diagnostic.py:/diagnostic.py:ro" \
    -v "$(realpath upstream-repo):/source:ro" -v "$PWD/parity.py:/workspace/parity.py:ro" \
    -v "$task/solution:/solution:ro" "$image" bash -ec '
    python3 parity.py
    bash /solution/solve.sh
    python3 smoke.py
    python3 /diagnostic.py
    cat /sys/fs/cgroup/memory.peak' | tee optical/audit.log
