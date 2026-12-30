#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")" && pwd)"
t="$(cd "$a/../../tasks/${a##*/}" && pwd)"
mode=$1
suite=${2:-dev}
run=${3:-1}
tag=bmebench-a-bme-206-neurips-brainpro-process-condition:r2
driver="$t/solution"
if [[ $mode != oracle ]]; then driver="$a/a-controls/$mode"; fi
name="sql-bme206-a-r2-$$"
scratch=$(mktemp -d "$a/tmp.XXXXXXXX")
cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || :
    rm -rf "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
cp "$t"/tests/* "$scratch"/
if [[ $suite != dev ]]; then
    [[ $suite =~ ^[0-9]+$ ]]
    sed -i "s/^MASTER_SEED = .*/MASTER_SEED = $suite/" "$scratch/grade.py"
fi
mkdir -p "$a/gates"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 -e SMOKE="${SMOKE:-}" --network none --memory=3g --name "$name" \
    -v "$scratch:/tests:ro" -v "$driver:/solution:ro" "$tag" bash -ec '
    /solution/solve.sh
    if [[ -n "${SMOKE:-}" ]]; then python3 /workspace/smoke.py; fi
    start=$SECONDS
    /tests/test.sh
    echo "wall_seconds $((SECONDS-start))"
    if test -r /sys/fs/cgroup/memory.peak; then echo "cgroup_peak_bytes $(cat /sys/fs/cgroup/memory.peak)"; fi
    echo "reward $(cat /logs/verifier/reward.txt)"
    cat /logs/verifier/results.json' 2>&1 | tee "$a/gates/$mode-$suite-$run.log"
