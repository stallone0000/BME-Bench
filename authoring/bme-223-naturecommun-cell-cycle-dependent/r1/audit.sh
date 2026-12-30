#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-223-naturecommun-cell-cycle-dependent
tag=bmebench-a-$id:r1
t=$(realpath "../../tasks/$id")
name=sql-223-a-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/audit.cpp:/workspace/audit.cpp:ro" "$tag" bash -ec '/solution/solve.sh; python3 smoke.py; sed s/clean_path.hpp/path.hpp/ /tests/verify_engine.cpp >grader.inc; g++ -std=c++17 -O3 audit.cpp -o audit; ./audit' 2>&1 | tee audit.log
