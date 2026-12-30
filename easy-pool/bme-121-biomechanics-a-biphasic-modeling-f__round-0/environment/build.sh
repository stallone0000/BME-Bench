#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -DNDEBUG -fPIC -shared -Isrc -I/usr/include/eigen3 \
    src/System/StateVector.cpp src/NewtonSolver/NewtonSolver.cpp bridge.cpp -o libwall.so
