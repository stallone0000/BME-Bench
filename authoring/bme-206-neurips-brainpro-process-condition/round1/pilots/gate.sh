#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")" && pwd)"
t="$(cd "$a/../../tasks/${a##*/}" && pwd)"
mode=$1
suite=${2:-dev}
run=${3:-1}
tag=bmebench-a-bme-206-neurips-brainpro-process-condition:dev
driver="$t/solution"
if [[ $mode != oracle ]]; then driver="$a/a-controls/$mode"; fi
override=()
if [[ $suite != dev ]]; then
    file="$(mktemp "$a/grade.XXXXXXXX")"
    trap 'rm -f "$file"' EXIT
    sed "s/^SEED = .*/SEED = $suite/" "$t/tests/grade.py" > "$file"
    override=(-v "$file:/tests/grade.py:ro")
fi
mkdir -p "$a/results"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g \
    -v "$t/tests:/tests:ro" -v "$driver:/solution:ro" "${override[@]}" "$tag" bash -ec '
    /solution/solve.sh
    start=$SECONDS
    /tests/test.sh
    echo "wall_seconds $((SECONDS-start))"
    if test -r /sys/fs/cgroup/memory.peak; then echo "cgroup_peak_bytes $(cat /sys/fs/cgroup/memory.peak)"; fi
    echo "reward $(cat /logs/verifier/reward.txt)"' 2>&1 | tee "$a/results/$mode-$suite-$run.log"
