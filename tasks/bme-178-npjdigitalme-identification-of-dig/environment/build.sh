#!/bin/sh
set -eu
python3 emit.py > model.hpp
g++ -O3 -fno-math-errno -std=c++17 -shared -fPIC bridge.cpp -o kernel.so
