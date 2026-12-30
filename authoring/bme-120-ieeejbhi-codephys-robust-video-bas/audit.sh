#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
image="bmebench-a-$id:dev"
docker image inspect "$image" --format '{{.Id}} {{.Os}} {{.Architecture}}' >repair/image.txt
docker run --rm --network none --memory 2800m --cpus 2 \
    -v "$task/tests:/tests:ro" -v "$PWD/check_fixture.py:/check.py:ro" \
    -v "$(realpath upstream-repo):/source:ro" -v "$PWD/parity.py:/workspace/parity.py:ro" \
    -v "$task/solution:/solution:ro" "$image" bash -ec '
    python3 parity.py
    python3 /check.py
    bash /solution/solve.sh
    python3 smoke.py
    cat /sys/fs/cgroup/memory.peak' | tee repair/audit.log
