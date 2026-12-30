#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace/core/models
# Full exact posterior, stratified dictionary, all losses, greedy construction
# followed by one full best-improvement replacement sweep.
sed -i 's/rng,3072/rng,1024/' reduce.py
sed -i "/^    lib.polish/,+1d" reduce.py
sed -i 's/restart<6/restart<1/;s/step<48/step<16/' exchange.cpp
g++ -std=c++17 -O3 -fPIC -shared exact.cpp exchange.cpp -o sum.so
