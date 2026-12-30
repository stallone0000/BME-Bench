#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace/core/models
# Penalized piecewise weighted least squares with inverse-variance weights.
sed -i 's/pass<8/pass<2/;s/pass==7/pass==1/g;s/cost+=min(r,12.);/cost+=r;/' calibration.cpp
g++ -std=c++17 -O3 -fPIC -shared calibration.cpp exact.cpp exchange.cpp refine.cpp -o sum.so
