#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
cp "$src"/{order.R,effects.R,search.cpp} .
g++ -O3 -std=c++17 -shared -fPIC search.cpp -o search.so
