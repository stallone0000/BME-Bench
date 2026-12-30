#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
T="$(realpath "../../tasks/$id")"
mkdir -p checks
for test in "$@"; do
    if [[ "$test" == oracle* ]]; then
        mount="$T/solution:/solution:ro"; action=/solution/solve.sh
    else
        mount="$PWD/a-controls/$test:/control:ro"; action=/control/run.sh
    fi
    docker run --rm --network none --memory 2800m --memory-swap 2800m --cpus=2 \
        -v "$T/tests:/fixtures:ro" -v "$mount" "bmebench-a-$id:dev" \
        bash -ec "cp -r /fixtures /tests; $action; time /tests/test.sh; echo reward=\$(cat /logs/verifier/reward.txt); cat /logs/verifier/results.json; echo; echo peak_bytes=\$(cat /sys/fs/cgroup/memory.peak)" 2>&1 | tee "checks/$test.log"
done
