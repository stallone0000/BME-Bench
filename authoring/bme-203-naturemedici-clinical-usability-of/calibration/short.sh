#!/bin/bash
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"
T="$(cd "$A/../../tasks/$(basename "$A")" && pwd)"
tag=bmebench-a-bme-203-naturemedici-clinical-usability-of:r1
name="a203-cal-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --name "$name" --memory=3g --memory-swap=3g \
    -v "$T/solution:/solution:ro" -v "$T/tests:/tests:ro" -v "$A/calibration:/cal:ro" -v "$A/a-controls:/controls:ro" "$tag" bash -ec '
    /controls/strong_competent_baseline
    mv panel.so baseline.so
    /solution/solve.sh
    mv panel.so oracle.so
    for v in "$@"; do g++ -shared -fPIC -O3 -march=native -ffast-math -std=c++17 "/cal/$v.cpp" -o "$v.so"; done
    PYTHONPATH=/workspace:/tests python3 -u /cal/short.py "$@"
' run "$@"
