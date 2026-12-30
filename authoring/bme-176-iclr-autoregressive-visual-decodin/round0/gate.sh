#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$here")
task=$(cd "$here/../../tasks/$id" && pwd)
tag=bmebench-a-$id:dev
cd "$here"
mkdir -p runs
function evaluate_case() {
    local name=$1 step input="$task/tests"
    case $name in
    fresh*) input="$here/fresh"; step='/solution/solve.sh';;
    reference*) step='/solution/solve.sh';;
    *) step="/controls/$name/run.sh";;
    esac
    docker run --rm --network none --cpus=2 --memory=2900m --memory-swap=2900m \
        -v "$input:/tests:ro" -v "$task/solution:/solution:ro" -v "$here/a-controls:/controls:ro" \
        "$tag" bash -ec "$step"'
        start=$(date +%s%N)
        /tests/test.sh
        echo ns $(( $(date +%s%N)-start ))
        echo peak $(cat /sys/fs/cgroup/memory.peak)
        echo reward $(cat /logs/verifier/reward.txt)' > "runs/$name.log" 2>&1
    tail -4 "runs/$name.log"
}
for name in "$@"; do evaluate_case "$name"; done
