#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 audit.py
bash run-r2.sh audit 'bash /solution/solve.sh
g++ -O3 -std=c++17 -shared -fPIC /tests/exact_dp.cpp -o /tmp/reference.so
python3 /private/brute-r2.py >/logs/verifier/brute.txt
python3 /private/geometry-r2.py >/logs/verifier/geometry.json
cat /logs/verifier/{brute.txt,geometry.json}'
