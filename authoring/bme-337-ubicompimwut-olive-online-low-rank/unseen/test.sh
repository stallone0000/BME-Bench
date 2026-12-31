#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
cp /opt/engine/*.hpp /opt/engine/run.cpp .
cp /workspace/trainer.{cpp,hpp} .
flags=(-std=c++17 -O2 -I/usr/include/eigen3)
g++ "${flags[@]}" -I/opt/engine /tests/bench.cpp /opt/engine/*.o -o rig
g++ "${flags[@]}" run.cpp trainer.cpp -o controller
python3 /tests/score.py
