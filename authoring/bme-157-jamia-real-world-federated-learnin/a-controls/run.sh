#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
task="$(realpath ../../..)/tasks/$id"
image="bmebench-a-$id:dev"
mode=$1
if [[ $mode == build ]]; then exec docker build -t "$image" "$task/environment"; fi
if [[ $mode == clean ]]; then docker rmi -f "$image" || true; exit; fi

run=$2
offset=${3:-0}
dir="$PWD/repair-results/$run"
mkdir -p "$dir/verifier"
suite="$task/tests"
stage=$(mktemp -d)
name="bme157a-$run-$$"
cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    rm -rf "$stage"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
if ((offset)); then
    # Only the deployment RNG seeds change, including data, annotation and training.
    cp "$suite"/*.py "$suite/test.sh" "$stage/"
    sed -i -E 's/^([ ]+"seed": )([0-9]+),$/\1'"$offset"' + \2,/' "$stage/independent_generator.py"
    test "$(grep -c "\"seed\": $offset + " "$stage/independent_generator.py")" = 6
    suite=$stage
fi
printf '%s\n' "$offset" > "$dir/offset.txt"
(cd "$suite" && sha256sum *.py test.sh) > "$dir/tests.sha256"
(cd "$task" && sha256sum solution/solve.sh environment/CONTRACT.md) > "$dir/task.sha256"
script="bash /control/apply.sh"
if [[ $mode == oracle ]]; then script="bash /solution/solve.sh"; mode=nop; fi
check="bash /tests/test.sh"
if [[ $run == smoke ]]; then check="python3 /check_ranking.py && python3 smoke/run_smoke.py"; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --network none --memory 3g --memory-swap 3g --name "$name" -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$suite:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/$mode:/control:ro" -v "$dir:/logs" \
    -v "$PWD/check_ranking.py:/check_ranking.py:ro" \
    "$image" bash -ec "$script; $check; cat /sys/fs/cgroup/memory.peak > /logs/peak_bytes.txt" 2>&1 | tee "$dir/console.log"
