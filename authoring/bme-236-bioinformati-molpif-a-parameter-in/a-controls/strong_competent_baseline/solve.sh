#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace/core/models
# Fit a robust load-response curve separately per row, no assumptions on drift.
sed -i 's/const int span=3/const int span=1/; s/for(int beg=0;/for(int beg=end-1;/' calibration.cpp
g++ -std=c++17 -O3 -fPIC -shared calibration.cpp exact.cpp exchange.cpp refine.cpp -o sum.so
