#!/bin/bash
set -eu
cd /workspace/core/models
cp /solution/{exact.cpp,exact.py,reduce.py,anneal.cpp} .
sed -i '/^    def interdependency_modeling/,$d' model.py
cat /solution/head.inc >> model.py
g++ -std=c++17 -O3 -fPIC -shared exact.cpp anneal.cpp -o sum.so
