#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
t=$(realpath "../../../tasks/$id")
saved=$(realpath ../../../synth/b-verify-jobs/"$id-oracle"/*/verifier/results.json)
docker run --rm --network none --cpus 2 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -v "$t/environment:/source:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$saved:/saved.json:ro" -v "$PWD/replay.py:/replay.py:ro" -w /workspace bmebench-base-physics-robotics:arm64 bash -ec 'cp -r /source/. .; sh /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /replay.py'
