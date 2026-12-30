#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash run-r2.sh audit-pareto 'bash /solution/solve.sh
g++ -O3 -std=c++17 -shared -fPIC /tests/exact_dp.cpp -o /tmp/reference.so
python3 /private/pareto-r2.py >/logs/verifier/pareto.json
cat /logs/verifier/pareto.json'
