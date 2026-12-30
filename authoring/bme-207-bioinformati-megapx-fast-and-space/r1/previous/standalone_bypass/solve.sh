#!/bin/bash
set -eu
cd /workspace
cp /solution/standalone.cpp .
g++ -std=c++20 -O3 standalone.cpp -o screen
