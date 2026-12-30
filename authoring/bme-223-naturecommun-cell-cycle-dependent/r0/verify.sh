#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=$(realpath "../../tasks/bme-223-naturecommun-cell-cycle-dependent")
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$t/tests"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
py=/data/shared/envs/netbench-audit-scipy/bin/python3
cat "$t"/solution/{model,marginal}.inc > ref.cpp
g++ -std=c++17 -O3 -I"$t/environment" "$t/environment/main.cpp" ref.cpp -o ref
"$py" check_exact.py
g++ -std=c++17 -O2 -I"$t/environment" "$t/environment/main.cpp" audit_graph.cpp -o audit
"$py" audit_cases.py
