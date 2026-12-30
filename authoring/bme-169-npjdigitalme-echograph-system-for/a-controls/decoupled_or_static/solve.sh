#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace
# Exact posterior and independent per-field residual minimization.
sed '/    auto norm=/,/^}$/c\    e.initialize(cdf,0);\n    for(auto \&p:e.rows){copy_n(p.x.begin(),n,out);out+=n;}\n}' /solution/balance.cpp >marginal.cpp
g++ -O3 -std=c++17 -shared -fPIC marginal.cpp -o balance.so
