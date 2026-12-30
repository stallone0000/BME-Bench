#!/bin/bash
set -eu
cd /workspace/core/models
cp /solution/{calibration.cpp,exact.cpp,exact.py,reduce.py,exchange.cpp,refine.cpp} .
sed -i '/^    def interdependency_modeling/,$d' model.py
cat /solution/head.inc >> model.py
g++ -std=c++17 -O3 -fPIC -shared calibration.cpp exact.cpp exchange.cpp refine.cpp -o sum.so
