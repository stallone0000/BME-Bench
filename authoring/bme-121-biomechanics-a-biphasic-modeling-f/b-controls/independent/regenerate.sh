#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-121-biomechanics-a-biphasic-modeling-f
suite=/data/shared/benchmarks/bme-bench/tasks/$id/tests
docker run --rm --network none --memory 3g --cpus 2 -v "$PWD/../solver.cpp:/reference.cpp:ro" -v "$suite:/suite:ro" "bmebench-b-$id:verify" bash -ec '
cp /reference.cpp src/NewtonSolver/NewtonSolver.cpp
./build.sh
cp -r /suite /tests
PYTHONPATH=. python3 /tests/make.py
cmp /suite/cases.json /tests/cases.json'
