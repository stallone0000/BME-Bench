#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")"/{planner.cpp,diffusion.py,cell.py} .
cp "$(dirname "$0")"/{paths.py,replay.cpp,calibration.py} .
g++ -O3 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -fPIC -shared -I/usr/include/eigen3 planner.cpp replay.cpp -o _planner.so
python3 smoke.py
