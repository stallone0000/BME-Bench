#!/bin/bash
set -eu
cd /workspace
g++ -std=c++17 -O3 /controls/standalone_bypass/map.cpp -o mapper
./mapper < tiny.in
