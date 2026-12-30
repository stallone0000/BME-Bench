#!/bin/bash
set -euo pipefail
base=$(dirname "$(realpath "$0")")
a=$(dirname "$base")
id=${a##*/}
t=$a/../../tasks/$id
name=sql-a210-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
for run in "$@"; do
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      --name "$name" --network none --memory 4g -v "$a/a-controls:/private/a-controls:ro" -v "$t/tests:/suite:ro" -v "$t/solution:/solution:ro" "bmebench-a-$id:r1" bash -ec '
        cp -r /suite /tests
        case "$1" in
          calibration*) sed -i "s/0x7746203012ULL/0x39387A2301ULL/" /tests/gen_suite.cpp; /solution/solve.sh ;;
          confirm*) sed -i "s/0x7746203012ULL/0xB07035462AULL/" /tests/gen_suite.cpp; /solution/solve.sh ;;
          fresh*) sed -i "s/0x7746203012ULL/0xAA1256D809ULL/" /tests/gen_suite.cpp; /solution/solve.sh ;;
          dev*|pilot*) /solution/solve.sh ;;
          r0_winner*) cp /private/a-controls/r0_winner/*.cpp src/ ;;
          *) /private/a-controls/"${1%_repeat}" >&2 ;;
        esac
        /tests/test.sh >&2
        cat /logs/verifier/results.json
        echo peak $(cat /sys/fs/cgroup/memory.peak) >&2
      ' bash "$run" > "$base/$run.json" 2>"$base/$run.log"
    cat "$base/$run.log"
done
