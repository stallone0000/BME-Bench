#!/bin/bash
set -euo pipefail
base=$(dirname "$(realpath "$0")")
a=$(dirname "$base")
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
name=sql-a210-r2-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM
for run in "$@"; do
 if [[ $run == fresh* ]]; then : "${FRESH_SEED:?supply the private XOR mask}"; printf "%s\n" "$FRESH_SEED" > "$base/$run.seed"; fi
 docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory 4g -v "$a/a-controls:/private/a-controls:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/suite:ro" "bmebench-a-$id:r2" bash -ec '
    cp -r /suite /tests
    case "$1" in
      fresh*) sed -i "s/std::mt19937_64 rng(cfg.seed);/std::mt19937_64 rng(cfg.seed ^ $2);/" /tests/verifier_core.cpp; /solution/solve.sh ;;
      dev*|cal*) /solution/solve.sh ;;
      r1_winner) cp /private/a-controls/r1_winner/*.cpp src/ ;;
      *) /private/a-controls/"$1" >&2 ;;
    esac
    if [[ $1 == dev ]]; then make smoke >&2; fi
    /tests/test.sh >&2
    echo peak $(cat /sys/fs/cgroup/memory.peak) >&2
    cat /logs/verifier/results.json
    ' bash "$run" "${FRESH_SEED:-0}" > "$base/$run.json" 2>"$base/$run.log" || { cat "$base/$run.log"; exit 1; }
 cat "$base/$run.log"
done
